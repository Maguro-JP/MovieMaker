"""短編の脚本、絵コンテ、差分レンダリング。"""
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import re
import tempfile

from . import fine_choice
from .ai_movie import BLEND_NOTICES, ai_python, generate, one_sample, run_process
from .atomic_output import atomic_output, publish_new_file
from .disposal import own_work
from .save_location import moved_note, ready_work_folder, save_video, work_folder
from .cutting import JOINS, SIZES, Clip, Movie, run_ffmpeg
from .instruction import Request
from .media_check import require_decodable_video, source_codec, source_color
from .named_things import TALE_PEOPLE

CANVASES = {
    "横 16:9": ((640, 360), "横  1280 × 720"),
    "正方形 1:1": ((640, 640), "正方形  1080 × 1080"),
    "縦 9:16": ((360, 640), "縦  720 × 1280"),
}
FX = ("なし", "雨", "雨と足音", "足音", "波", "風", "鈴")
MOODS = ("幻想的", "静か", "軽快", "なし")
ENGINES = {"fine": f"AI 作画 {fine_choice.NAME}", "h3": "MiniMax H3 動画", "wan14i": "Wan 2.2 A14B 動画"}
# 場面の最初のコマの絵から動かす生成モデル。資料絵を選んでいればその絵、無ければ「きれいな絵」で描いた絵から始める
PICTURED = ("h3", "wan14i")
# 前の版で、資料絵を使っていた生成モデル。できている場面を見分けるためだけに残す
ONCE_PICTURED = ("vace", "vace_cpu")
# 新規生成に対応しない旧モデルと、旧映像の互換先。脚本のモデルIDは変更せず、利用者の明示的な選択を待つ。
GONE_ENGINES = {"turbo": "fine", "standard": "fine", "wan": "wan14i", "wan14": "wan14i", "vace": "wan14i", "vace_cpu": "wan14i"}
# 崩れやすいのでやめた物の、前の版の画面での名前。替えたことを伝えるときに使う（wan14 は、替えても名前が同じなので入れない）
GONE_NAMES = {"turbo": "SD-Turbo 下書き", "standard": "SD-Turbo 標準", "wan": "Wan 2.1 動画", "vace": "Wan VACE 資料絵", "vace_cpu": "VACE CPU 試作"}
# 「AI 作画で作る」で替える生成モデル。チャットの「文章から動画 / AI 作画」と同じ物
DRAWING = "fine"
# 1 場面の長さの上限。Wan の動画モデルは 16 fps・81 コマ（5 秒分）までしか作れず、超えた分は動きが遅くなる。
SCENE_LIMITS = {"h3": 5, "wan14i": 5}
# 差し替え素材のうち、写すだけで mp4 に入る映像の形式。ほかの形式（VP8、ProRes、Theora など）は H.264 に変換する。
MP4_VIDEO = ("h264", "hevc", "vp9", "av1", "mpeg4", "mjpeg", "mpeg2video", "mpeg1video", "png", "jpeg2000")
SAMPLE = "雨の降る東京を舞台に、黒猫が路地裏を歩き、最後に少女と出会う30秒のアニメを作って。幻想的な雰囲気で、BGMと効果音も付けて。"


def scene_limit(engine):
    return SCENE_LIMITS.get(engine, 10)


@dataclass(frozen=True)
class Made:
    """AI 作画に替える前に作った、場面の映像。画風や指示などの設定は、映像のファイルの名前が表す（made_path）。"""
    engine: str
    path: str  # 絶対パス。別のフォルダーに保存しても、同じ映像を使うため
    picture: str = ""  # 作ったときの資料絵の指紋。資料絵が無くなっても、同じ設定かどうかを確かめるため


@dataclass(frozen=True)
class Shot:
    action: str
    words: str = ""
    seconds: int = 5
    fx: str = "なし"
    take: int = 0
    source: str = ""  # 差し替えた素材
    made: Made | None = None  # AI 作画に替える前に作った映像。使うのは、設定が作ったときと同じ間だけ（usable）


@dataclass(frozen=True)
class Story:
    brief: str
    shots: tuple
    style: str = "映画風の光、横長の構図"
    cast: str = ""
    mood: str = "幻想的"
    engine: str = "fine"
    seed: int = 41
    voice: bool = True
    subtitles: bool = True
    reference: str = ""
    join: str = "カット"
    canvas: str = "横 16:9"
    anchor: bool = False
    looks: tuple = ()  # 見本にした絵の、場面の指示。新しい順（settled_looks）。空なら、今の 1 つ目の場面を見本にする

    def validate(self):
        if not all(isinstance(field, str) for field in (self.brief, self.style, self.cast, self.mood, self.engine, self.reference, *self.looks)):
            raise ValueError("脚本の形式が不正です。")
        if type(self.anchor) is not bool or type(self.seed) is not int or not 0 <= self.seed <= 2147483647 or type(self.voice) != bool or type(self.subtitles) != bool:
            raise ValueError("シード、読み上げ、字幕の設定が不正です。")
        if not 0 <= len(self.shots) <= 30 or self.engine not in (*ENGINES, *GONE_ENGINES) or self.mood not in MOODS or self.join not in JOINS:
            raise ValueError("場面数、生成方式、音楽を確認してください。")
        if not isinstance(self.canvas, str) or self.canvas not in CANVASES:
            raise ValueError("画面の比率を選んでください。")
        for i, shot in enumerate(self.shots, 1):
            if not isinstance(shot.action, str) or not isinstance(shot.source, str) or not shot.action.strip() or type(shot.seconds) != int or not 1 <= shot.seconds <= 10 or shot.fx not in FX:
                raise ValueError(f"場面 {i} の映像、長さ（1〜10秒）、効果音を確認してください。")
            if not isinstance(shot.made, Made | None):
                raise ValueError("脚本の形式が不正です。")
            if not isinstance(shot.words, str) or type(shot.take) != int or not 0 <= shot.take <= 9999:
                raise ValueError("台詞かテイク番号が不正です。")

    def check_lengths(self, selected=None, folder=None):
        """これから生成する場面が生成方式の上限を超えていれば断る。以前の脚本を開いて直せるよう、保存と読み込みでは見ない。

        folder を渡すと、映像が素材に残っている場面は見ない。その場面は作り直さないので、長さが上限を
        超えていても、字幕・音楽・つなぎだけを変えて書き出せる。
        """
        limit = scene_limit(self.engine)
        over = [str(i+1) for i, shot in enumerate(self.shots)
                if not shot.source and shot.seconds > limit and selected in (None, i)
                and not (folder and visual_path(self, shot, folder).exists())]
        if over:
            raise ValueError(f"場面 {'、'.join(over)} が長すぎます。{ENGINES[self.engine]} の場面は {limit} 秒までです。"
                             "長さを短くするか、場面を分けてください。")

    def check_engine(self, selected=None, folder=None):
        """前の脚本は保存できるが、作れない生成モデルを新たに動かさない。"""
        if self.engine in GONE_ENGINES and any(not shot.source and not (folder and visual_path(self, shot, folder).is_file())
                for i, shot in enumerate(self.shots) if selected in (None, i)):
            raise ValueError(f"旧生成モデル {self.engine} は現在の短編で新しく作れません。生成モデルを選び直してください。")

    def save(self, path, folder=None):
        """folder は、素材のある作品のフォルダー（省くと、脚本と同じ所）。"""
        # 項目を足すと、前の版はその脚本を開けない。完成動画は、書き出したときの写しから探す（finished_movie）
        self.validate()
        keep_original(Path(path), self)
        folder = Path(folder or Path(path).parent)
        def place(name):
            """作品のフォルダーの中の物は、フォルダーごと移しても見つかるよう、相対の場所で書く。"""
            full = (folder/name).resolve()
            return full.relative_to(folder.resolve()).as_posix() if full.is_relative_to(folder.resolve()) else str(name)
        shots, made = [], []
        for shot in self.shots:
            item = asdict(shot)
            del item["made"]
            kept = None if shot.source else shot.made
            if kept:
                if usable(self, shot, folder):
                    item["source"] = place(visual_path(self, shot, folder))  # 記録を読まない前の版でも、映像を失わずに開ける
                kept = dict(asdict(kept), path=place(kept.path))
            shots.append(item)
            made.append(kept)
        data = {"story_version": 1, **asdict(self), "shots": shots,
                "reference": place(self.reference) if self.reference else ""}
        # 前の版は、output だけは読み飛ばす。ほかの名前では、前の版がこの脚本を開けない
        if extra := {name: value for name, value in (("made", any(made) and made), ("looks", data.pop("looks"))) if value}:
            data["output"] = extra
        data = json.dumps(data, ensure_ascii=False, indent=2)
        atomic_output(path, lambda p: Path(p).write_text(data, encoding="utf8"), ".json")

    @staticmethod
    def gone_name(path):
        """脚本が選んでいた、もう使わない生成モデルの名前。今も使う物なら空。"""
        engine = json.loads(Path(path).read_text(encoding="utf8")).get("engine")
        return GONE_NAMES.get(engine, "") if isinstance(engine, str) else ""

    @classmethod
    def load(cls, path, folder=None):
        """folder は、素材のある作品のフォルダー（省くと、脚本と同じ所）。"""
        data = json.loads(Path(path).read_text(encoding="utf8"))
        if not isinstance(data, dict) or data.pop("story_version", None) != 1:
            raise ValueError("脚本ファイルを選んでください。")
        record = data.pop("output", None)  # 完成動画の名前が入った脚本も開く。名前は使わない
        data["shots"] = tuple(Shot(**item) for item in data["shots"])
        looks = record.get("looks") if isinstance(record, dict) else None
        story = cls(**data, looks=tuple(look for look in looks if isinstance(look, str) and look) if isinstance(looks, list) else ())
        gone = story.engine if isinstance(story.engine, str) and story.engine in GONE_ENGINES else ""
        story.validate()
        folder = Path(folder or Path(path).parent)
        record = record.get("made") if isinstance(record, dict) else None
        if not isinstance(record, list) or len(record) != len(story.shots):
            record = [None]*len(story.shots)
        if story.reference and not (folder/story.reference).is_file():
            # 前の版は絶対パスで書いたので、フォルダーを移すと見つからない。脚本の隣の、同じ名前の絵を使う。
            # 作ったときの指紋が残っていれば照らし合わせ、名前だけが同じ別の絵を資料絵にしない。
            beside = folder/Path(story.reference).name
            known = {item["picture"] for item in record
                     if isinstance(item, dict) and item.get("picture") and isinstance(item["picture"], str)}
            if beside.is_file() and (not known or reference_digest(beside) in known):
                story = replace(story, reference=str(beside))
        elif story.reference:
            story = replace(story, reference=str(folder/story.reference))
        shots = tuple(item and recorded(shot, item, folder) or recognized(story, shot, folder) for shot, item in zip(story.shots, record))
        return replace(story, shots=tuple(before(story, gone, shot, folder) for shot in shots) if gone else shots)


MEDIA_WORD = r"(?:短編|ショート|縦|横)?(?:動画|映像|アニメーション|アニメ|ムービー|映画|作品)"
NUMBER = r"\d+(?:[.．]\d+)?"
DIGIT = "一二三四五六七八九十百"
# 「数十秒」「何十分」「二、三秒」は決まった長さではない。数の途中からは読まない。
KANJI = rf"(?<![数何幾{DIGIT}])(?<![{DIGIT}][、,・〜～])[{DIGIT}]+"
# 長さの指定（1分30秒、2分半、1.5分、30秒、一分半、三十秒）。「5分後」「3分の1」「5分咲き」は長さではない。
# 漢数字は「十分に」「五分五分」「一秒でも早く」のように長さでない語にも使うので、長さと分かる形だけを読む。
# 分だけの語は「間」か映像の語が続くとき、秒は文の区切りか「くらい」などが続くとき。
# 「あと10秒の命」「残り3秒」は残りの時間、「1分1秒を争う」「1秒でも早く」は言い回しで、動画の長さではない。
LENGTH = (rf"(?<!あと)(?<!残り)(?<![\d.．])(?:(?P<minutes>{NUMBER})\s*分(?:\s*(?P<extra>\d+|{KANJI})\s*秒|(?P<half>半))?"
          rf"|(?P<kminutes>{KANJI})分(?:(?P<kextra>{KANJI}|\d+)秒|(?P<khalf>半)|(?=間|の?{MEDIA_WORD}))"
          rf"|(?P<seconds>{NUMBER})\s*秒"
          rf"|(?P<kseconds>{KANJI})秒(?=間|の?{MEDIA_WORD}|くらい|ぐらい|ほど|程度|以内|で(?:作|お願)|[。、\s]|$)"
          rf")(?!後|前|遅|ごと|咲|の\d|の命|を(?:争|惜|大切|数|刻)|でも(?:早|速|長|遅|惜)|\s*(?:\d+|[{DIGIT}]+)\s*秒)")
# 長さに続く「の動画を作って」などの言い回しと、取り除いたあとに残る助詞。
LENGTH_PHRASE = re.compile(
    r"(?:(?:長さ|尺|時間)(?:は|を|が)?\s*)?(?:約|およそ|合計)?" + LENGTH +
    r"(?:間|ほど|くらい|ぐらい|程度|以内)?"
    rf"(?P<media>の?{MEDIA_WORD}(?!風|館))?"
    r"(?:です|の(?!ん)|で|[をにはがと](?![ぁ-ん])|(?=[をに](?:作|し|お願)))?"
    r"(?:[をに]?(?:作って|作成して|作成|お願いします|お願い|して)(?:ください)?)?")


def number(text):
    """「90」「1.5」「三十」「百二十」を数にする。"""
    if not text:
        return 0
    if not re.fullmatch(KANJI, text):
        return float(text.replace("．", "."))
    total = digit = 0
    for char in text:
        if char in "十百":
            total += (digit or 1) * (10 if char == "十" else 100)
            digit = 0
        else:
            digit = "一二三四五六七八九".index(char) + 1
    return total + digit


def duration(brief, default=30):
    match = re.search(LENGTH, brief)
    if not match:
        return default
    total = (number(match["minutes"] or match["kminutes"])*60
             + number(match["extra"] or match["kextra"] or match["seconds"] or match["kseconds"])
             + (30 if match["half"] or match["khalf"] else 0))
    return min(180, max(3, round(total)))


def effect(text):
    if "雨" in text:
        return "雨と足音" if "歩" in text else "雨"
    return next((fx for fx in ("波", "風", "鈴", "足音") if fx in text), "なし")


def anchors(brief):
    """依頼文に含まれる場面を、欠落時の補助に使う。"""
    visual = brief
    for match in LENGTH_PHRASE.finditer(brief):
        # 「…と出会う30秒のアニメを作って。」の後ろは、雰囲気や音の指定として場面に含めない。
        if match["media"] and LENGTH_PHRASE.sub("", brief[:match.start()]).strip(" 、。\n"):
            visual = brief[:match.start()]
            break
    visual = LENGTH_PHRASE.sub("", visual)
    visual = re.split(r"ナレーション|BGM|効果音|字幕", visual, maxsplit=1, flags=re.I)[0]
    visual = re.sub(r"(?:を作って|を作成|。$|、$)", "", visual)
    parts = [re.sub(r"[をの]$", "", part.strip(" 、。"))
             for part in re.split(r"(?:[。！？\n]|、)(?:(?:その後|最後に|そして|次に)、?)?", visual)]
    # 「軽快な音楽を付けて」は音の指定で、場面ではない。
    parts = [part for part in parts if not re.search(r"(?:音楽|曲)を(?:付け|つけ|入れ)", part)]
    if any(parts):
        return [part for part in parts if part]
    if re.search(LENGTH, brief):
        media = next((m["media"] for m in LENGTH_PHRASE.finditer(brief) if m["media"]), "映像")
        return [media.removeprefix("の")]
    return [brief.strip()]


def without_length(text, brief):
    """モデルの行から、依頼文の長さの写しと「30秒の動画」の類を除く。「あと10秒で発射」などの台詞の数字は残す。"""
    requested = {match[0] for match in re.finditer(LENGTH, brief)}
    def remove(match):
        if match["media"]:
            return ""
        if re.search(LENGTH, match[0])[0] not in requested:
            return match[0]
        # 依頼文の写しなら、前後の字ごと依頼文にある。行が長さの語句だけのときも、写しとして除く。
        around = text[max(0, match.start()-2):match.end()+2]
        return "" if around in brief or not text.replace(match[0], "").strip(" 、。") else match[0]
    cleaned = LENGTH_PHRASE.sub(remove, text)
    if cleaned != text:  # 除いた跡に「。」を残さない
        cleaned = re.sub(r"^[ 、。]+|(?<=。)[ 、。]+", "", cleaned)
    return cleaned.strip(" 、")


# 時刻・季節・天気の語の組。1 つの依頼文に同じ組の語が 2 つ以上あれば、場面ごとに変わるものとして扱う。
WHEN = (("朝", "昼", "夕", "夜"), ("冬", "夏", "秋", "春"), ("雨", "晴れ", "雪"))


def conflict(brief, text):
    for group in WHEN:
        requested = [word for word in group if word in brief]
        if len(requested) == 1 and any(word in text and word not in requested for word in group):
            return True
    return False


def story_seconds(action, told):
    """「秒の」のある行が、物語の場面か。「5秒の導入」のように、動画の長さだけを書いた行には描く中身が無い。

    長さを表す語は数え切れないので、場面だと言い切れる形だけを通す。依頼文に出てくる人や物が主語で、動きを表す述語で終わる行。
    主語は、秒数の後ろか（あと10秒の命と知った少年が走る）、すぐ前（選手が10秒の壁を破る）にある。
    """
    if not re.search(r"(?:[うくぐすつぬぶむるた]|んだ)(?<!です)(?<!ます)$", action.rstrip("。 ")):
        return False
    after = action.index("秒の")
    for match in WHO.finditer(action):
        name = re.findall(WORD, match[1])[-1]
        if (action[match.end()-1] in "がは" and name in told and not NOT_CAST.fullmatch(name)
                and (match.end() > after or re.match(r"、?(?:あと|残り|約)?[\d.．一二三四五六七八九十百]+\s*秒の", action[match.end():]))):
            return True
    return False


def joined_revision(scene, note):
    """修正依頼で脚本のモデルの行を使えないときの案。元の映像の指示に、修正内容をつなぐ。"""
    return f"{scene.rstrip('。 ')}。{note.strip()}"


# 「映像：」「修正後の映像：」「映像の描写：」のような、行の見出し。「夜の場面：」は映像の一部なので、当てはめない。
HEADING = r"(?:修正後の)?(?:映像|画面)(?:の(?:描写|指示))?"
# 文の終わりの述語（「犬が海で遊ぶ」の「遊ぶ」）。
PREDICATE = re.compile(r"[一-龥々ァ-ヶーA-Za-z0-9]*[ぁ-んー]*[うくぐすつぬぶむる]$")
ANGLES = ("遠景", "横からの構図", "クローズアップ", "俯瞰", "正面", "広角")  # 依頼文で補った場面の、映像の指示の終わりに付ける語
INTERNAL = r"この一場面|元の映像|修正内容"  # アプリがモデルに渡した言葉。案に写させない


def follows_revision(action, scene, note):
    """映像の文が、元の場面を保ったまま、修正内容を映しているか。"""
    def share(words):
        return bool(words) and 2*sum(word in action for word in words) >= len(words)
    scene = re.sub(rf"。(?:{'|'.join(ANGLES)})$", "", scene)
    kept, asked = (set(re.findall(r"[一-龥々]+|[ァ-ヶー]+|[A-Za-z0-9]+", text)) for text in (scene, note))
    # 「ゆっくり」「きらきら」のように、ひらがなだけの修正内容は、4 文字の並びで比べる。
    kana = {note[i:i+4] for i in range(len(note)-3) if re.fullmatch(r"[ぁ-んー]{4}", note[i:i+4])}
    new = {word for word in asked if word not in scene}
    reflected = share(new) if new else any(word in action and word not in scene for word in kana)
    return reflected and share(kept)


def loose_revision(lines, brief, scene, note):
    """「映像 | 台詞」の形を外した答えから、案に使える（映像, 台詞）を探す。無ければ None。

    断り、作業の説明、お願いの文も、元の場面と修正内容の語を含む。言い回しは数え切れないので除かず、
    映像だと言い切れる形だけを使う。元の映像と同じ述語で終わる一文で、「、」などの記号や「〜は」の混ざらない物。
    """
    predicate = PREDICATE.search(scene.split("。")[0].strip())
    if not predicate:
        return None
    for line in lines:
        if re.search(INTERNAL, line):
            continue
        cells = [cell.strip("「」 ") for cell in line.split("|")]
        body = re.sub(rf"^{HEADING}[：:]\s*", "", cells[0])
        # 「映像の描写 | 犬が走る」のように、書き方の見本を 1 列目に写した行は、次の列が映像
        if len(cells) > 1 and re.fullmatch(HEADING, body):
            cells = cells[1:]
            body = cells[0]
        action = re.sub(r"の?(?:様子|姿)を描写(?:する|します)?$", "", body.rstrip("。 "))
        # 「、」の前には「わかりました、」のような返事が、「と」の後ろには「難しいと考える」のような話し手の考えが付きうる
        if (re.fullmatch(r"[一-龥々ぁ-んァ-ヶーA-Za-z0-9０-９・]+", action) and action.endswith(predicate[0])
                and (not action.endswith("と"+predicate[0]) or "と"+predicate[0] in scene) and ("は" not in action or "は" in scene)
                and follows_revision(action, scene, note) and not conflict(brief, action)):
            return action, cells[1] if len(cells) > 1 else ""
    return None


# 場面ではない行: 書き方の見本、欄の見出し、音だけの指定。「音楽に合わせて踊る」「台詞を練習する」は、映す場面
NOT_PICTURE = re.compile(
    r"描写|短い(?:台詞|セリフ)|^説明|^---|^(?:映像|画面)$"
    r"|^(?:短い|背景の?)?(?:台詞|セリフ|全?カット数|ナレーション|音楽|BGM)(?:$|[：:はの]|\s*\d)"
    r"|^[^、。がでに]*(?:音楽|BGM)(?:が(?:流れ|かか|鳴|響)[^、。]*|(?:を|は)[^、。]*(?:流|付け|つけ|入れ|なし)[^、。]*)$")


def picture_cells(line):
    """脚本の 1 行を、(映像, 台詞) に分ける。映像の前と後ろに付いた、書き方の見本の写しを除く。"""
    cells = [cell.strip("「」 ") for cell in line.split("|")]
    # 「映像の描写 | 犬が走る | 台詞」のように、見本を 1 列目に写した行は、次の列が映像。2 列だけの行は、映像か台詞か決められない
    if len(cells) > 2 and cells[1] and re.fullmatch(HEADING, cells[0]):
        cells = cells[1:]
    action = re.sub(rf"^{HEADING}[：:]\s*", "", cells[0])
    action = re.sub(r"(?:の?(?:様子|姿|場面|シーン))?を描写(?:する|します|した)?。?$", "", action)
    return action.strip("「」 "), cells[1] if len(cells) > 1 else ""


def parse_plan(answer, brief, seconds, count):
    answer = answer.rsplit("</think>", 1)[-1].strip()
    if "<think>" in answer:
        raise ValueError("脚本モデルの出力が完了していません。")
    revising = count == 1 and brief.startswith("この一場面のみを修正。") and "。修正内容：" in brief
    told = brief.split("元の映像：", 1)[-1].rsplit("。台詞：", 1)[0] if revising else brief
    rows, lines = [], []
    for line in answer.replace("｜", "|").replace("黑猫", "黒猫").replace("*", "").splitlines():
        line = line.strip().lstrip(" |\t")
        line = re.sub(r"^\s*(?:[-#]+|(?:カット|シーン|場面)?\s*\d+[.、:：)])\s*", "", line).strip()
        lines.append(line)
        action, sep, words = line.partition("|")
        action = action.strip("「」 ")
        words = words.split("|")[0].strip("「」 ")
        if not revising:
            action, words = picture_cells(line)
            action, words = without_length(action, brief), without_length(words, brief)
        elif re.search(INTERNAL, action):
            continue
        if (not sep or len(action) < 3 or "秒の" in action and not story_seconds(action, told)
                or (re.search(r"描写|台詞|カット数|ナレーション|音楽|^映像$|^説明|^---", action) if revising else NOT_PICTURE.search(action))):
            continue
        if action not in [row[0] for row in rows]:
            rows.append((action, words))
    if not answer.strip():
        raise ValueError("脚本を作れませんでした。依頼を具体的にしてください。")
    if revising:
        original = brief.rsplit("。台詞：", 1)[-1]
        rows = [row for row in rows if not conflict(brief, row[0])]
        if not rows:
            scene, note = told.split("。修正内容：", 1)
            loose = loose_revision(lines, brief, scene, note)
            # 使える行が無くても、待たせたあとで断らない。元の映像に修正内容をつないだ案を出し、台詞は元のままにする。
            rows = [loose or (joined_revision(scene, note), "")]
    parts = anchors(brief)
    shots = []
    for i in range(count):
        length = seconds//count + int(i < seconds%count)
        part = parts[round(i*(len(parts)-1)/max(1,count-1))]
        if i < len(rows) and not conflict(brief, rows[i][0]):
            action, words = rows[i]
            if words and (conflict(brief, words) or "台詞" in words or revising and re.search(INTERNAL, words)):
                words = "" if revising else part
        else:
            action = f"{part}。{ANGLES[i%len(ANGLES)]}"
            words = part
        if len(words) > length*5:
            phrases = re.split(r"[、。！？,.!？]", words)
            words = next((v for v in phrases if 1 < len(v) <= length*5), "")
            if not words and len(part) <= length*5 and not revising:
                words = part
        if revising and not words:
            words = original
        sound = "なし" if "無音" in brief or re.search(r"効果音(?:は)?(?:なし|不要)", brief) else effect(action+" "+brief)
        shots.append(Shot(action, words, length, sound))
    return tuple(shots)


LIGHT = "映画風の光"  # 「背景・画風」の欄の初期値
WORD = r"[一-龥ァ-ヶーA-Za-z0-9]+"
# 「白い灯台」「銀髪のアンドロイド」「森の中」のような、修飾の付いた名詞。
NAME = rf"(?:{WORD}(?:の|[しきさか]?[いな]))*{WORD}"
# 「黒猫が」「少年は」「少女と」「狼に出会う」の、助詞の前の名詞。「上がる」などの送り仮名は助詞ではない。
# 「手がかり」は 1 語。「チャイムが鳴る」「足音が響く」の主語は音で、映す人物ではない。
WHO = re.compile(rf"({NAME})(?:が(?![るっりられ響]|かり|鳴[るりっ])|は|と|に(?=出会|会[ういっ]|再会))")
# ひらがなを含む名前の登場人物。ひらがなの並びは名詞かどうかを形で見分けられないので、決まった語だけを読む。
# どれも 1 語だけで正しく英訳されることを、翻訳モデルで確かめた（動物の書き方は generate_ai.kana_names が直す）。
KANA_WHO = ("おばあさん|おじいさん|お(?:母|父|姉|兄)さん|おばさん|おじさん|赤ちゃん|女の[子人]|男の[子人]|お(?:姫|ひめ)さま|お姫様|お巡りさん|"
            "うさぎ|ねずみ|こねこ|ねこ|こいぬ|いぬ|きつね|たぬき|ひつじ|しろくま|くま|ことり|ひよこ|ぺんぎん|らいおん|ぱんだ|おばけ")
KANA_CAST = (rf"(?:(?<![ぁ-ん])|(?<=[とやの]))(?:[白黒赤青]い|[小大]さな|大きな)?(?:{KANA_WHO})(?:の(?:親子|兄弟|家族))?"
             r"(?=が|は(?!し)|と|も(?!い[なぬ])|に(?:出会|会|再会))")
# 登場人物にしない語: 時や天気、依頼の言い回し、代名詞、「キラキラと」「パッと」の類。
NOT_CAST = re.compile(r"最後|最初|次|今|今日|明日|後|前|時|中|間|上|下|舞台|場所|背景|雰囲気|物語|映像|動画|画面|音|声|"
                      r"雨|雪|風|霧|雷|嵐|台風|波|日|陽|夕日|朝日|月|星|空|雲|夜|朝|昼|夕方|春|夏|秋|冬|光|影|"
                      r"自然|意外|不思議|二度|彼|彼女|私|僕|誰|何|([ァ-ヶー]{2,3})\1|.*ッ")
# 場所の語の終わり。「自転車で」「笑顔で」のような手段や様子を、舞台にしない。
PLACE = re.compile(r"(?:中|上|下|前|奥|裏|外|辺|街|町|村|森|林|山|海|川|湖|池|空|駅|店|部屋|家|城|公園|学校|教室|屋上|宇宙|島|国|"
                   r"京|都|阪|県|市|橋|道|畑|庭|浜|岸|港|谷|丘|原|館|室|屋|場|園|通り|路地|寺|神社|砂漠|ホーム|カフェ|ビル)$")
# 「路地裏を歩く」「港を船が進む」の通る場所と、「森の中で」の居る場所。
WHERE = re.compile(rf"({NAME})を(?:{NAME}[がは])?(?:歩[くきい]|走[るりっ]|進[むみん]|飛[ぶびん]|泳[ぐぎい]|旅[すし]|散歩|駆け|"
                   rf"渡[るりっ]|通[るりっ]|巡[るりっ]|登[るりっ]|さまよ[うい]|漂[うい]|横切)|({NAME})で(?![すしもはき])")
# 画風の語。「田園風景」「台風」と、吹く風（「ビル風の吹く交差点」）は画風ではない。
LOOK = re.compile(r"(?!ビル風)[一-龥ァ-ヶー]{2,}風(?!の(?:吹|強|中|音))(?=[のでにな、。\s]|アニメ|$)|アニメ調|水彩調|和風|洋風|実写|写実的|水彩画|水彩|油絵|"
                  r"サイバーパンク|スチームパンク|レトロ|近未来|モノクロ|白黒|セピア|[一-龥ァ-ヶー]+な雰囲気")
MEDIA = re.compile(r"(?:短編|ショート|縦|横)?(?:動画|映像|アニメーション|アニメ|ムービー|映画|作品)")
# 「海へ行く」「城に着く」の行き先。場所が変わる話かどうかを数えるのに使う。
GOES = re.compile(rf"({NAME})(?:へ|まで|に(?=行|向か|着|入|飛び込|帰|戻|出|落|到))")
# 主語のある句。登場人物は、最初に主語が出る文で紹介されるものとして扱う。
SUBJECT = re.compile(r"(?<!な)が(?![るっりられ]|かり)|は")
# 話の途中から先を示す、文の始まりの語。
LATER = re.compile(r"(?:その後|最後に|そして|次に|やがて|すると)、?$")
# 「生き物」「乗り物」「話し手」のように、動詞に続く 1 文字は語の一部で、名詞ではない。
STEM = "きぎしじちびみりえけげせべめれ"
# 共通の語は、1 語ずつ英訳される。1 文字の語は別の語や読みの英字になりやすい（鯉、鶴、蛍）ので、
# 1 語だけで正しく英訳されることを翻訳モデルで確かめた語だけを入れる。
ALONE = "猫犬侍敵狐男女鳥馬竜龍熊船魚鹿猿兎虎亀蛙蝶蜂象豚牛羊鼠狼王姫神鬼母父兄弟姉妹娘妻夫孫僧鷹烏鳩蛇蟻鯨貝花木車針"
# 1 語だけで英訳すると別の語になることを確かめた語（和風と洋風は読みの英字や別の国、先生は Doctor）。
FRAGILE = ("和風", "洋風", "先生")
# 「風」を付けると英訳が崩れ、付けなければ決まった英語になる画風の語。
PLAIN_LOOK = ("サイバーパンク", "スチームパンク", "レトロ", "近未来")
# 「柴犬のコロ」「白い猫のミケ」の 2 文字のカタカナは名前。名前は絵にならず、英訳で別の語になるので、種類の語だけを入れる。
# 「森のクマ」のように、カタカナの側が種類や物の語のときは、そのまま入れる。
PET_NAME = re.compile(rf"(.*{WORD})の(?!クマ|ネコ|イヌ|サル|トリ|ハト|カメ|ヘビ|ウシ|ウマ|ブタ|カニ|エビ|タコ|イカ|ゾウ|トラ|シカ|リス|ロボ|"
                      r"キー|ドア|バス|ビル|ペン|パン|ママ|パパ|メカ)[ァ-ヶー]{2}")


def clause_sentences(brief, parts):
    """anchors の句ごとの、依頼文の何番目の文にあるかの番号と、「最後に」などで始まる文の番号の集まりを返す。"""
    numbers, late, end = [], set(), 0
    for part in parts:
        at = brief.find(part, end)
        if at < 0:  # 長さの語句を除いた句は、そのままの形では依頼文に無い
            at = max(brief.find(part[:2], end), end)
        number = len(re.findall(r"[。！？\n]", brief[:at]))
        if number not in numbers and LATER.search(brief[:at]):
            late.add(number)
        numbers.append(number)
        end = at + 1
    return numbers, late


def shared_design(brief):
    """依頼文から、全場面の指示に足す（「人物・衣装」の文, 「背景・画風」の文）を取り出す。

    場面は 1 つずつ別に映像にする。どの場面にも同じ登場人物と舞台の語が同じ言い方で入っていないと、
    場面ごとに別の人・別の場所の絵になる。脚本のモデルは、舞台や人物を書かない行や崩れた行を返すことがあるので、
    その出力には頼らず、依頼文から決まった形で取り出す。指示は句読点で区切って英訳されるので、短い句を読点でつなぐ。
    全場面に入るので、途中の文から出る人物と場所、場所が変わる話の場所、1 文字の舞台は入れない。
    迷う語を入れなければ、その場面の指示だけで映像にするので、入れない側に倒す。
    """
    parts = [part for part in anchors(brief) if re.search(r"[ぁ-んァ-ヶ一-龥]", part) and not MEDIA.fullmatch(part)]
    text = "、".join(parts)
    stage = [m[1] or m[2] for m in re.finditer(r"([^、]+?)[をが]舞台|(?:舞台|場所)は([^、]+?)(?:です|で)?(?=、|$)", text)]
    # 長い句は英訳が崩れるので、終わりの名詞の句だけにする。
    stage = [phrase if len(phrase) <= 16 else re.search(rf"(?:{NAME})?$", phrase)[0] for phrase in stage]
    nouns = [part for part in parts if len(part) <= 14 and re.fullmatch(rf"[^がをはにでへと]*{WORD}", part)]
    declared = bool(stage)
    if len(parts) == 1 or len(nouns) < len(parts):  # 名詞の句だけが並ぶ依頼文は、場面の一覧
        stage += nouns[:2]
    # 最初に主語が出る文（無ければ、最初の動きの文）までが、話の始まり。
    numbers, late = clause_sentences(brief, parts)
    lead = next((number for number, part in zip(numbers, parts)
                 if SUBJECT.search(part) and not re.search(r"舞台|場所", part)), None)
    if lead is None:
        lead = next((number for number, part in zip(numbers, parts) if part not in nouns), -1)
    opening = "、".join(part for number, part in zip(numbers, parts) if number <= lead)
    introduced = "" if lead in late else "、".join(part for number, part in zip(numbers, parts) if number == lead)

    def find_places(source):
        return {m[1] or m[2] for m in WHERE.finditer(source) if m[1] or PLACE.search(m[2])}
    visited = find_places(text) | {m[1] for m in GOES.finditer(text) if PLACE.search(m[1])}
    # 舞台が明記されていれば、ほかの場所はその中の一場面。場所が 2 つ以上あれば、場面ごとに場所が変わる。
    if not declared and len(visited) == 1:
        stage += [place for place in find_places(opening) if not any(place in phrase for phrase in stage)]
    for group in WHEN:
        if len({word for word in group for phrase in stage if word in phrase}) > 1:
            stage = [phrase for phrase in stage if not any(word in phrase for word in group)]
    def plain(look):
        return look.removesuffix("風") if look.removesuffix("風") in PLAIN_LOOK else look
    # 1 文字の語（空、川）は、単独では別の語に英訳されやすい。
    stage = [plain(phrase) for phrase in dict.fromkeys(stage)
             if len(phrase) > 1 and not any(word in phrase for word in FRAGILE)][:3]
    looks = [plain(look) for look in dict.fromkeys(m[0] for m in LOOK.finditer(brief))
             if look not in LIGHT and look not in FRAGILE and not any(plain(look) in phrase for phrase in stage)]
    if "アニメ" in brief and not any("アニメ" in look for look in looks):
        looks.append("アニメ調")
    cast = []
    for match in re.finditer(rf"(?P<kana>{KANA_CAST})|{WHO.pattern}", introduced):
        if match["kana"]:
            # 目のまわりの「くま」、「ことりと音がする」、「くまもと」は、動物ではない
            shadow = match["kana"].endswith("くま") and re.search("目|まぶた|顔|寝不足|徹夜|眠れ|化粧|疲れ|濃い|ひどい|くまができ", introduced)
            other_word = re.match("くまもと|ことりと|いぬがみ", introduced[match.end() - len(match["kana"]):])
            if not shadow and not other_word and not any(match["kana"] in other for other in cast):
                cast.append(match["kana"])
            continue
        who = match[2]
        head = re.search(rf"{WORD}$", who)[0]
        name = who if len(who) <= 12 else head
        tail = len(who) == 1 and introduced[:match.start()][-1:] in tuple(STEM)
        named = PET_NAME.fullmatch(name)
        if named and not PLACE.search(named[1]):
            name = named[1]
        unsafe = name in FRAGILE or len(name) == 1 and name not in ALONE
        if not (tail or unsafe or NOT_CAST.fullmatch(head) or any(name in other or other in name for other in cast)
                or any(name in phrase for phrase in stage)):
            cast.append(name)
    return "、".join(cast[:3]), "、".join([*stage, *looks[:2], LIGHT])


def direction(brief):
    """依頼に明記された演出だけを設定欄に反映する。"""
    result = {}
    for name, label in (("voice", "読み上げ|ナレーション"), ("subtitles", "字幕")):
        if re.search(rf"(?:{label})(?:は)?(?:なし|不要)", brief):
            result[name] = False
    if re.search(r"(?:BGM|音楽)(?:は)?(?:なし|不要)", brief, re.I):
        result["mood"] = "なし"
    else:
        for mood in MOODS[:-1]:
            if mood in brief:
                result["mood"] = mood
                break
    if "無音" in brief:
        result.update(mood="なし", voice=False)
    return result


def worker(config, check, progress):
    with work_folder() as temp:
        run_process([ai_python(gpu=False), "-u", str(Path(__file__).with_name("story_worker.py"))],
                    Path(temp), check, lambda _name, msg: progress(msg), dict(config, cpu=True))


def check_plan_length(seconds, engine):
    """自動の脚本で作れる長さ（1 場面の上限 × 30 場面）を超えていれば断る。"""
    limit = scene_limit(engine)
    if seconds > 30*limit:
        raise ValueError(f"{ENGINES[engine]} の短編は {30*limit} 秒までです（{limit} 秒 × 30 場面）。長さを短くしてください。")


def write_plan(brief, seconds, check, progress, count=None, engine="fine"):
    if not brief.strip():
        raise ValueError("作りたい映像を入力してください。")
    if count is None:
        check_plan_length(seconds, engine)
        limit = scene_limit(engine)
        count = min(30, seconds, max(2, round(seconds / 5), -(-seconds // limit)))
    with work_folder() as temp:
        output = Path(temp) / "scenario.txt"
        worker(dict(task="scenario", brief=brief, count=count, output=str(output)), check, progress)
        answer = output.read_text(encoding="utf8")
        shots = parse_plan(answer, brief, seconds, count)
        if any(s.action.endswith(ANGLES) for s in shots):
            progress("脚本の不足部分を依頼文の場面から補いました。")
        return shots


def key(*values):
    return sha256(json.dumps(values, ensure_ascii=False).encode()).hexdigest()[:20]


# 人と動物の語。「人物・衣装」の欄の句が、服や持ち物ではなく、場面に出る者かどうかを、終わりの語で見分ける
ANIMALS = (r"[猫犬狐狸狼熊馬竜龍鳥兎虎鹿猿鼠牛豚羊象亀蛙蛇魚鯨鷹烏鳩蝶蜂]|獅子|怪獣|うさぎ|ねずみ|こねこ|ねこ|こいぬ|いぬ|きつね|たぬき|ひつじ|くま|ことり|ひよこ|ぺんぎん|らいおん|ぱんだ|(?:"
           r"ドラゴン|ネコ|イヌ|ウサギ|クマ|キツネ|タヌキ|オオカミ|ライオン|パンダ|ペンギン|ネズミ|サル|ウマ|ゾウ|キリン|シカ|ヒツジ|ヤギ|ウシ|ブタ|ニワトリ|ヒヨコ|カエル|ヘビ|サメ|"
           r"イルカ|クジラ|フクロウ|カラス|スズメ|ハムスター|コアラ|ゴリラ|ラッコ|アザラシ|ペガサス|ユニコーン|(?<![ァ-ヶー])(?:リス|トラ|カメ|ワシ|タカ|ハト))(?![ァ-ヶー])")
BEINGS = (rf"{KANA_WHO}|{TALE_PEOPLE}|少年|[王息双迷弟]子|子ども|子供|こども|青年|[女男]性|生徒|[歌選騎助投捕]手|[主新夫妊]婦|花[嫁婿]|(?<=[山画作曲楽険検真術芸道理明門論説語手築])家|"
          r"[人者女男児士師員兵生官客]|巫女|侍|王様?|姫|神|鬼|娘|妻|夫|兄|弟|姉|妹|父親?|母親?|孫|僧|敵|怪物|妖[精怪]|天使|天狗|悪魔|幽霊|(?:"
          r"ロボット|アンドロイド|サイボーグ|アイドル|モデル|ダンサー|シェフ|コック|バリスタ|ランナー|ボクサー|レーサー|パイロット|サラリーマン|ビジネスマン|サンタ(?:クロース)?|"
          r"ピエロ|アスリート|バレリーナ|プリンセス|メイド|ナース|カップル|カウボーイ|スパイ|エイリアン|ヒーロー|モンスター|ゾンビ|エルフ|サムライ)(?![ァ-ヶー])|" + ANIMALS)
BEING, ANIMAL = (re.compile(f"(?:{words})$") for words in (BEINGS, ANIMALS))
_ENDS = "(?:達|たち|同士)?(?![一-龥ァ-ヶー])"  # 神社、王国、人形のような、別の物の名前の始まりではない
SOMEONE = re.compile(rf"(?:{BEINGS}){_ENDS}|彼|[二三四五2-5２-５]人|ふたり|みんな|皆|全員|仲間|相手|互い|一緒|家族|群れ")
_MANY = "[一二三四五六七八九十数何全大]"
_CALLED = re.compile(rf"(?:{KANA_WHO}|(?<!{_MANY})(?!{_MANY}+人)[一-龥ァ-ヶー]*(?:{BEINGS})){_ENDS}")


def in_both(look, scene):
    """文 look と文 scene の、どちらにも出る人と動物の、scene での呼び名。"""
    there = [found[0] for found in _CALLED.finditer(look)]
    return list(dict.fromkeys(name for name in (found[0] for found in _CALLED.finditer(scene))
                              if any(one.endswith(name) or name.endswith(one) for one in there)))


def appearing(cast, action):
    """「人物・衣装」の文のうち、場面の指示 action に要る分。

    名前の出ていない人と動物は外す。入れておくと、その服や色が、出ている人に移る（騎士だけの場面の騎士が、竜の赤いマントを着る）。
    だれが出るのかを読み切れない場面では、外さない。"""
    items = [item.strip() for item in re.split("[、,，]", cast)]
    beings = [at for at, item in enumerate(items) if BEING.search(item)]
    absent, rest = [], action
    for at in beings:
        name = re.search(rf"(?:{KANA_WHO}|{WORD})$", items[at])[0]
        kind = name[-1] if name[-1] in "猫犬狐狸狼熊馬竜龍鳥兎虎鹿猿鼠牛豚羊象亀蛙蛇魚鯨鷹烏鳩蝶蜂" else name  # 「黒猫」は、「猫」だけでも指す
        if kind in action:
            rest = rest.replace(name, "").replace(kind, "")
        else:
            absent.append(at)
    if not absent or len(absent) == len(beings) or SOMEONE.search(rest):
        return cast
    gone = set()
    for at in absent:
        gone.add(at)
        if at - 1 not in beings:  # 人が 2 人続けて並んだあとの服は、どちらの物か分からないので残す
            while at + 1 < len(items) and at + 1 not in beings:
                at += 1
                gone.add(at)
    return "、".join(item for at, item in enumerate(items) if at not in gone)


def visual_prompt(story, shot, everyone=False):
    """場面の絵を描く指示。everyone は、場面に出ない人の語も入れていた、前の版の指示。"""
    cast = story.cast if everyone else appearing(story.cast, shot.action)
    return "。".join(part for part in (shot.action, cast, story.style) if part).replace("。。", "。")


# どの場面の絵も、1 つ目の場面の絵を見本にして描く生成モデル。文章だけから描くと、場面が替わるたびに、登場人物の見た目と画風が替わる
SAME_LOOK = ("turbo", "standard", "fine")
LOOKS = 20  # 覚えておく見本の数


def draws_scenes(story):
    """場面の絵を、文章から描くか。資料絵の無い動画モデルは、場面ごとの最初のコマを、見本に合わせて描いてから動かす。"""
    return story.engine in SAME_LOOK or story.engine in PICTURED and not story.reference


def sample_of(story):
    """場面の絵の見本にする、1 つ目の場面の（文, シード）。見本を使わない生成モデルと、生成する場面が無いときは空。"""
    first = next(iter(story.looks), "") or next((shot.action for shot in story.shots if not shot.source), "")
    return (visual_prompt(story, Shot(first)), story.seed) if first and draws_scenes(story) else ()


def settled_looks(story, folder):
    """これから作る場面の見本を先頭にした、見本の並び（Story.looks）。

    今の場面のどれかに、その見本で作った映像が残っている間は、1 つ目の場面を書き直しても、消しても、見本を替えない。
    替えると、できている場面まで、全部を作り直すことになる。替えるときも、前の見本は後ろに残す。「元に戻す」で、前の映像に戻れる。"""
    drawn = [shot for shot in story.shots if not shot.source]
    now = next((look for look in story.looks if any(found(made_path(replace(story, looks=(look,)), shot, folder)).is_file() for shot in drawn)),
               drawn[0].action if drawn else "")
    return tuple(dict.fromkeys((now, *story.looks) if now else story.looks))[:LOOKS]


@lru_cache(maxsize=8)
def _content_digest(path, modified, size):
    """ファイルの中身の指紋。更新時刻と大きさが同じ間は、読み直さずに覚えた値を返す。"""
    return sha256(Path(path).read_bytes()).hexdigest()


def reference_digest(path):
    """資料絵の指紋。場面の映像の名前は長さの欄を動かすたびに場面の数だけ作るので、大きな絵を毎回は読まない。"""
    info = path.stat()
    return _content_digest(str(path), info.st_mtime_ns, info.st_size)


def usable(story, shot, folder):
    """AI 作画に替える前に作った映像（shot.made）を、今の設定の映像として使うか。

    画風、指示、長さなどを変えると使わず、ほかの場面と同じように、今の生成モデルで作り直す。元に戻せば、また使う。
    現行モデルは従来どおり。旧脚本の作成済み映像は、新規生成できるモデルを選び直しても保持し、明示的な作り直しでのみ置き換える。
    """
    made = shot.made
    return bool(made and not shot.source and (story.engine in (DRAWING, made.engine, GONE_ENGINES.get(made.engine))
                     or made.engine in GONE_ENGINES and story.engine in (*ENGINES, *GONE_ENGINES))
                and Path(made.path).name in names(story, shot, folder, made)
                and (Path(made.path) if made.engine in GONE_ENGINES else found(Path(made.path))).is_file())


def names(story, shot, folder, made):
    """今の設定で、made の生成モデルが作る映像の名前。補間で作った物と、重ね合わせで作った物。前の版の名前も入る。"""
    ways = [(looks, False) for looks in ([(look,) for look in story.looks] or [()])] + [((), True)]
    paths = [made_path(replace(story, engine=made.engine, looks=looks), shot, folder, made.picture, former) for looks, former in ways]
    return [name for path in paths for name in (path.name, blended_path(path).name)]


def recorded(shot, item, folder):
    """脚本に書いた、前の生成モデルの映像の記録を読む。読めない記録は使わず、None を返す。"""
    try:
        made = Made(**item)
        made = replace(made, path=str((folder/made.path).absolute()))
    except (TypeError, ValueError, OSError):
        return None
    if made.engine not in (*ENGINES, *GONE_ENGINES) or not isinstance(made.picture, str):
        return None
    return replace(shot, source="", made=made)


def before(story, gone, shot, folder):
    """もう作らない生成モデル gone で作ってある、この場面の映像を覚えさせる。無ければ、そのまま返す。"""
    if shot.source or shot.made:
        return shot
    path = visual_path(replace(story, engine=gone), shot, folder)
    return replace(shot, made=Made(gone, str(path.absolute()), picture_digest(story, gone, folder))) if path.is_file() else shot


def recognized(story, shot, folder):
    """記録が無い脚本（前の版が保存し直した物）と、記録を読めない場面。素材の場所が、今の設定で前の生成モデルが作る物なら、生成した場面として読む。"""
    path = Path(shot.source)
    if story.engine != DRAWING or path.parent != Path("素材") or not path.name.startswith("scene-"):
        return shot
    for engine in (*ENGINES, *GONE_ENGINES):
        made = Made(engine, str((folder/path).absolute()), picture_digest(story, engine, folder))
        if engine != DRAWING and path.name in names(story, shot, folder, made):
            return replace(shot, source="", made=made)
    return shot


def visual_path(story, shot, folder):
    """場面の映像の場所。まだ無いときは、これから作る場所。"""
    made = shot.made
    if made and not shot.source and made.engine in GONE_ENGINES and Path(made.path).name in names(story, shot, folder, made):
        # 記録された旧映像は、同じstemの別映像へ勝手に差し替えない。
        # 旧方式のままでは失われた映像を生成し直せないので、元の場所を返して停止させる。
        if usable(story, shot, folder) or story.engine in GONE_ENGINES:
            return Path(made.path)
    path = found(Path(made.path) if usable(story, shot, folder) else made_path(story, shot, folder))
    if path.exists():
        return path
    # 前の見本で作った場面と、前の版で作った場面。作り直すまでは、そのまま使う
    others = [found(made_path(replace(story, looks=(look,)), shot, folder)) for look in story.looks[1:] if draws_scenes(story)]
    return next((other for other in (*others, found(made_path(story, shot, folder, former=True))) if other.exists()), path)


def made_before(story, folder):
    """前の版が、見本を使わずに作った場面の番号。人や場所が、ほかの場面とそろっていないことがある。"""
    return [number for number, shot in enumerate(story.shots, 1) if draws_scenes(story) and not shot.source
            and (path := visual_path(story, shot, folder)).exists() and not usable(story, shot, folder)
            and path == found(made_path(story, shot, folder, former=True)) != found(made_path(story, shot, folder))]


def found(path):
    """重ね合わせで作った物しか無い間は、それを場面の映像として扱う（再生と、長さの確認のため）。"""
    path = path.with_name(path.stem.removesuffix(BLENDED) + path.suffix)
    blended = blended_path(path)
    return blended if blended.exists() and not path.exists() else path


def picture_digest(story, engine, folder, missing=""):
    """資料絵を使う生成モデルのときの、資料絵の指紋。資料絵のファイルが無ければ missing。"""
    if engine not in (*PICTURED, *ONCE_PICTURED) or not story.reference:
        return ""
    try:
        return reference_digest(Path(folder)/story.reference)
    except OSError:
        return missing


def made_path(story, shot, folder, picture="", former=False):
    """story の生成モデルで、場面の映像を作る場所。

    picture は、資料絵のファイルが無いときに使う、作ったときの指紋。former は、見本を使わず、全員の語を入れて描いていた版が作った場所。"""
    words, sample = visual_prompt(story, shot, former), sample_of(story)
    digest = key(words, story.engine, story.seed, shot.take, shot.seconds)
    if story.canvas != "横 16:9":
        digest = key(digest, story.canvas)
    if story.engine in ("turbo", "standard"):
        # コマの間を絵の重ね合わせでつないでいた頃の場面（二重像が残る）を使い回さないための印。
        digest = key(digest, "rife1")
    if sample and not former and (words, shot.take) != (sample[0], 0):  # 見本その物の場面は、見本を使わない頃と同じ絵になる
        digest = key(digest, "look1", sample[0])
    if story.engine in PICTURED and story.reference:
        digest = key(digest, "first", picture_digest(story, story.engine, folder, picture) or None)
    if story.engine in ONCE_PICTURED:
        import os
        from .generate_ai import VACE
        fingerprint = picture_digest(story, story.engine, folder, picture) or None
        digest = key(digest, "vace2", story.anchor, fingerprint, os.getenv("MOVIEMAKER_VACE", VACE))
    return Path(folder) / "素材" / f"scene-{digest}.mp4"


BLENDED = "-blend"
# 重ね合わせで作った場面を作り直す前の知らせ。字幕や音楽だけを変えた仕上げ直しでも、作画が始まる理由を伝える。
BLEND_REMAKE = "前の版が絵の重ね合わせで作った場面を、今の作り方で作り直します。"


FINE_REMAKE = f"前の版が小さいモデルの絵で作った場面を、「{fine_choice.NAME}」で作り直します。"


def blended_path(path):
    """前の版が、選んだ作り方を使えず、代わりの作り方（絵の重ね合わせ、小さいモデルの絵）で作った場面の保存先。選んだとおりの場面（path）と分ける。"""
    return path.with_name(path.stem + BLENDED + path.suffix)


def is_blended(path):
    """代わりの作り方で作った場面の映像か。"""
    return path.stem.endswith(BLENDED)


def picture_file(engine, reference, folder):
    """資料絵を使う生成モデルのときの、資料絵の場所。使わないか、選んでいないときは None。選んだ絵が見つからなければ断る。"""
    if engine not in PICTURED or not reference:
        return None
    path = Path(folder) / reference
    if not path.is_file():
        raise ValueError("資料絵が見つかりません。「資料絵を選ぶ」で指定してください。")
    return path


def visual(story, shot, folder, check, progress):
    if shot.source:
        path = (Path(folder)/shot.source).resolve()
        if not path.is_file():
            raise ValueError(f"差し替え素材が見つかりません。{path.name}")
        return path
    if story.engine in GONE_ENGINES or usable(story, shot, folder) and shot.made.engine in GONE_ENGINES:
        path = visual_path(story, shot, folder)
        if path.is_file():
            progress("旧生成モデルの作成済み映像を再利用します")
            return path
        raise ValueError(f"旧生成モデル {story.engine} は現在の短編で新しく作れません。生成モデルを選び直してください。")
    picture = picture_file(story.engine, story.reference, folder)
    reference = str(picture.resolve()) if picture else ""
    if usable(story, shot, folder) and shot.made.engine not in GONE_ENGINES:
        story = replace(story, engine=shot.made.engine)
    path = visual_path(story, shot, folder)
    path.parent.mkdir(exist_ok=True)
    fine = story.engine == "fine"
    if is_blended(path):
        # 重ね合わせの場面は、物が二重に見える。小さいモデルの絵で代わりに作った場面は、形が崩れやすい
        path = path.with_name(path.stem[:-len(BLENDED)] + path.suffix)
        progress(FINE_REMAKE if fine else BLEND_REMAKE)
    if not path.exists():
        req = Request(visual_prompt(story, shot), None, shot.seconds, 24, str(path),
                      # きれいな絵と A14B は、出力と同じ大きさの映像にする。小さい映像にすると、描いた細部が消える
                      size=SIZES[CANVASES[story.canvas][1]] if fine or story.engine in PICTURED else CANVASES[story.canvas][0], engine="turbo" if fine else story.engine,
                      reference=reference, anchor=story.anchor,
                      seed=story.seed + shot.take, sample=sample_of(story))
        blended = []
        def note(name, detail):
            if detail in BLEND_NOTICES:
                blended.append(detail)
            progress(f"{name}  {detail}")
        def build(tmp):
            generate(req, tmp, check, note)
            require_decodable_video(tmp)
            check()
        def publish(tmp, destination):
            if blended and blended_path(destination).exists():
                return  # 重ね合わせの映像がすでにある。同じ作り方なので、上書きせずにそれを使う。
            publish_new_file(tmp, blended_path(destination) if blended else destination)
        atomic_output(path, build, ".mp4", publish=publish)
        if blended:
            path = blended_path(path)
    else:
        progress("作成済みの映像を再利用します")
    return path


def voice_path(story, shot, folder):
    voice = shot.words if story.voice else ""
    # "speed" は話速で長さを合わせる方式の印。波形を縮めた以前の音声を再利用しない
    return Path(folder)/"素材"/f"voice-{key(voice,shot.fx,shot.seconds,*(['speed'] if voice else []))}.wav"


def silent_scenes(story, folder):
    """台詞を読み上げられず、無音にした場面の番号。音声のワーカーが、音声の隣に印（.silent）を残す。"""
    return [i for i, shot in enumerate(story.shots, 1)
            if story.voice and shot.words and voice_path(story, shot, folder).with_suffix(".silent").is_file()]


def produce(story, folder, check, progress, selected=None, ready=lambda *_: None):
    story.validate()
    if not story.shots:
        raise ValueError("場面を追加してください。")
    folder = Path(folder).resolve()
    story.check_engine(selected, folder)
    story.check_lengths(selected, folder)
    assets = folder/"素材"
    assets.mkdir(exist_ok=True, parents=True)
    ready_work_folder(folder/"作品.mp4")
    # 差し替え素材は、時間のかかる生成を始める前に確かめる
    codecs = {}
    for i, shot in enumerate(story.shots):
        if shot.source and selected in (None, i):
            try:
                codecs[i] = source_codec(visual(story, shot, folder, check, progress))
            except ValueError as exc:
                # どの場面を直せばよいかを、画面が選べるようにする。英数字のファイル名で始まる文とは、空白で分ける
                raise ValueError(f"場面 {i+1} の{' ' if str(exc)[:1].isascii() else ''}{exc}") from exc
    if selected is not None:
        check()
        progress(f"場面 {selected+1} / {len(story.shots)}")
        src = visual(story, story.shots[selected], folder, check, progress)
        ready(selected, str(src))
        return src
    # 台詞の長さは合成して初めて分かる。時間のかかる映像より先に確かめる
    check()
    total = sum(s.seconds for s in story.shots)
    score = assets/f"music-{key(story.mood,total)}.wav" if story.mood != "なし" else None
    tracks = []
    materials = []
    for i, shot in enumerate(story.shots):
        voice = shot.words if story.voice else ""
        path = voice_path(story, shot, folder)
        tracks.append(path)
        if not path.is_file():
            materials.append(dict(index=i+1, path=str(path), seconds=shot.seconds, voice=voice, fx=shot.fx))
    make_score = score and not score.exists()
    if materials or make_score:
        progress("音楽・効果音・ナレーションを準備しています")
        with tempfile.TemporaryDirectory(dir=assets) as temp:
            pending = [dict(item, path=str(Path(temp)/Path(item["path"]).name)) for item in materials]
            worker(dict(task="audio", seconds=total, mood=story.mood, items=pending,
                        score=str(Path(temp)/score.name) if make_score else ""), check, progress)
            check()
            for file in sorted(Path(temp).iterdir(), key=lambda file: file.suffix):  # 印（.silent）を音声より先に置く
                file.replace(assets/file.name)
    sources = []
    # 「きれいな絵」を何枚も描くときは、見本の計算を 1 回で済ませる
    many = draws_scenes(story) and sum(not shot.source and not visual_path(story, shot, folder).is_file() for shot in story.shots) > 1
    with (own_work(tempfile.TemporaryDirectory(prefix="moviemaker-ai-", ignore_cleanup_errors=True)) if many else nullcontext()) as place, \
            one_sample(Path(place) / "sample" if place else None):
        for i, shot in enumerate(story.shots):
            check()
            progress(f"場面 {i+1} / {len(story.shots)}")
            src = visual(story, shot, folder, check, progress)
            ready(i, str(src))
            sources.append(src)
    clips = []
    for i, (shot, src, sound) in enumerate(zip(story.shots, sources, tracks)):
        check()
        progress(f"映像と音声を同期中  {i+1} / {len(sources)}")
        path = assets/f"clip-{key(str(src),src.stat().st_mtime_ns,sound.name,shot.seconds)}.mp4"
        if not path.exists():
            # 変換は場面の秒数ぶんの符号化で時間がかかるので、mp4 に入らない形式だけにする。
            # yuv420p は奇数の寸法を扱えないので、偶数にそろえる。1 px の辺は 2 px にする
            copied = codecs.get(i, "h264") in MP4_VIDEO
            # 変換すると、元の動画がどのソフトの物かを見分けられなくなるので、読み方をここで書き込む。
            color = "" if copied else source_color(src)
            video = (["-c:v", "copy"] if copied else
                     ["-vf", (color and color + ",") + r"scale=max(2\,trunc(iw/2)*2):max(2\,trunc(ih/2)*2)", "-c:v", "libx264",
                      "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p", *(["-colorspace", "bt709"] if color else [])])
            def mux(tmp):
                args = ["-stream_loop", "-1", "-i", str(src), "-i", str(sound),
                        "-map", "0:V:0", "-map", "1:a:0", "-t", str(shot.seconds),
                        *video, "-c:a", "aac", "-ar", "48000", tmp]
                run_ffmpeg(args, lambda: check() or False)
                require_decodable_video(tmp)
            atomic_output(path, mux, ".mp4", publish=publish_new_file)
        clips.append(Clip(str(path), shot.seconds*1000, shot.seconds*1000, audio=True,
                          caption=shot.words if story.subtitles else "", font=34, join=story.join,
                          origin="元動画" if shot.source else "生成", direction=shot.action))
    movie = Movie(tuple(clips), size=CANVASES[story.canvas][1], fps=24, music=str(score or ""), level=45)
    number = 1
    while any((folder/f"作品-{number:02d}{ext}").exists() for ext in (".movie.json",".mp4",".story.json")):
        number += 1
    stem = folder/f"作品-{number:02d}"
    from .cutting import render
    output = stem.with_suffix(".mp4")
    saved = render(movie, output, progress, lambda: check() or False)
    if saved and Path(saved) != output:
        # フォルダーに書けなくなっている。動画と揃いの控えも同じ所に置き、続きから編集できるようにする
        output = Path(saved)
        stem = output.with_suffix("")
        progress(moved_note(folder/"作品.mp4", output))
    # 中止や失敗で動画の無い json を残さないよう、動画が確定してから書く。
    movie.save(str(stem)+".movie.json")
    if edited_since(output):
        original_path(output).unlink()  # この動画の元の内容は、すぐあとに書く写しが持つ
    story.save(str(stem)+".story.json")
    return output


def content(story, folder=None):
    """動画に出る内容だけで比べるための脚本。

    依頼文と台詞の前後の空白は、動画に出ないので落とす。シードは、AI で生成する場面が無ければ、動画に出ない。
    folder を渡すと、素材と資料絵の場所を絶対パスにそろえる。同じファイルを、書き方の違いで別の物にしないため。
    前の生成モデルの映像は、使う場面だけ、生成モデルの違いとして見る。見本（looks）の違いは見ない。場面が同じなら、映像も同じ物を使っている。
    """
    def full(name):
        return str((Path(folder)/name).resolve()) if name and folder else name
    def made(shot):
        return Made(shot.made.engine, "") if shot.made and shot.made.engine != story.engine and usable(story, shot, folder or "") else None
    return replace(story, brief=story.brief.strip(), reference=full(story.reference), looks=(),
                   seed=story.seed if any(not shot.source for shot in story.shots) else 0,
                   shots=tuple(replace(shot, words=shot.words.strip(), source=full(shot.source), made=made(shot))
                               for shot in story.shots))


def has_movie(video):
    """編集用の .movie.json と揃っている完成動画か。"""
    return video.is_file() and video.with_suffix(".movie.json").is_file()


def original_path(video):
    """書き出したときの写し（作品-NN.story.json）を直接開いて変えたときに、元の内容を取っておく場所。

    同じ番号の動画がほかから上書きされたら、前の動画の控えを当てはめない。それで、動画の名前と中身から名前を決める
    （内容の同じ短編を 2 本書き出すと、中身だけでは見分けられない）。
    大きい動画を読み切らないよう、大きさと、両端の 64KB で見分ける。
    """
    edge = 65536
    with open(video, "rb") as file:
        size = file.seek(0, 2)
        file.seek(0)
        head = file.read(edge)
        file.seek(max(0, size-edge))
        digest = sha256(video.name.encode()+b"/"+str(size).encode()+b"/"+head+file.read(edge)).hexdigest()[:16]
    return video.parent/"素材"/f"元の脚本-{digest}.story.json"


def edited_since(video):
    """写しを変えたときの控えが、この動画にあるか。動画を読めないときは、無いものとして扱う。"""
    try:
        return original_path(video).is_file()
    except OSError:
        return False


def keep_original(path, story):
    """動画のある写しを違う内容で上書きする前に、元の内容を控える。動画が何から作られたかを、あとで確かめるため。"""
    video = path.with_suffix("").with_suffix(".mp4")
    if not re.fullmatch(r"作品-\d+\.story\.json", path.name) or not has_movie(video):
        return
    try:
        original = original_path(video)
        if original.is_file():
            return
        before = Story.load(path)
    except (OSError, ValueError, TypeError, AttributeError, KeyError):
        return  # 読めない写しからは、元の内容が分からない
    if content(before, path.parent) != content(story, path.parent):
        original.parent.mkdir(exist_ok=True)
        before.save(original, path.parent)


def finished_movie(path, story):
    """脚本 path の今の内容から作った最新の完成動画。編集用の .movie.json と揃っている物だけを返す。

    書き出したあとに直した脚本には、直す前の内容の動画を完成版として出さない。
    """
    path = Path(path)
    def same(copy, video):
        try:
            before = Story.load(original_path(video) if edited_since(video) else copy, path.parent)
        except (OSError, ValueError, TypeError, AttributeError, KeyError):
            return False  # 読めない写しは、この脚本の動画とは言えない
        return content(before, path.parent) == content(story, path.parent)
    video = path.with_suffix("").with_suffix(".mp4")
    if has_movie(video) and (not edited_since(video) or same(path, video)):
        return video
    # 書き出したときの写し（作品-NN.story.json）が、今の脚本と同じ内容の動画を探す。
    found = []
    for copy in path.parent.glob("作品-*.story.json"):
        video = copy.with_suffix("").with_suffix(".mp4")
        if has_movie(video) and same(copy, video):
            found.append((video.stat().st_mtime_ns, video.name, video))
    return max(found)[2] if found else None


def correct_motion(drawings, seconds, canvas, output, loop, check, progress, idle=None):
    """Build an independent take. It is not applied until the editor accepts it."""
    req = Request("", None, seconds, 24, str(output), size=(512,512) if idle and canvas=="正方形 1:1" else CANVASES[canvas][0],
                  engine="rife", crf=14)
    def build(tmp):
        generate(req, tmp, check, lambda label, msg: progress(f"{label}  {msg}"),
                 drawings=drawings, loop=loop, idle=idle)
        require_decodable_video(tmp)
        check()
    return Path(save_video(output, build, check=check))


def generate_drawings(reference, prompt, provider, canvas, seed, folder, check, progress):
    if not reference or not Path(reference).is_file() or not prompt.strip():
        raise ValueError("資料絵と動作の指示を指定してください。")
    config = dict(engine="drawing", provider=provider, prompt=prompt, seed=seed,
                  size=CANVASES[canvas][0], reference=str(Path(reference).resolve()))
    folder = Path(folder).resolve()
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        root = Path(tmp)
        config["folder"] = tmp
        def note(title, msg):
            progress(f"{title}  {msg}")
        # 料金のかかる依頼なので、失敗しても、自動では送り直さない
        run_process([ai_python(gpu=False), "-u", str(Path(__file__).with_name("generate_ai.py"))], root, check, note, dict(config, cpu=True))
        check()
        count = 6 if provider == "openai_full" else 4
        files = [f"key{i}.png" for i in range(count)]
        if not all((root/file).is_file() for file in files+["request.json"]):
            raise ValueError("原画が不足しています。")
        target = Path(tempfile.mkdtemp(prefix="原画-",dir=folder))
        for file in files+["request.json","sheet.png"]:
            if (root/file).is_file():
                (root/file).replace(target/file)
    return [str(target/file) for file in files]


def portrait_take(reference, eyes, direction, smile, seconds, output, check, progress, hd=False, acting=None, publish=publish_new_file):
    if acting and acting.get("full"):
        from .reference_picture import load
        advice = "元の構図を使うには有効な画像を選び超解像をオフにしてください。"
        if hd:
            raise ValueError(advice)
        size = load(reference, advice).size()
        dimensions = tuple(max(2,2*round(x*768/max(size.width(),size.height())/2))
                           for x in (size.width(),size.height()))
    else:
        dimensions = (1024,1024) if hd else (512,512)
    req = Request("", None, seconds, 24, str(output), size=dimensions,
                  engine="portrait", reference=str(reference))
    def build(tmp):
        generate(req, tmp, check, lambda label, msg: progress(f"{label}  {msg}"),
                 portrait=(eyes, direction, smile), acting=acting)
        require_decodable_video(tmp)
        check()
    return Path(save_video(output, build, publish=publish, check=check))


def wan_idle_take(reference,prompt,seconds,seed,size,output,check,progress,engine="wan14i"):
    if not prompt.strip() or size not in ((512,768),(768,512),(640,640),(704,1280),(1280,704),(832,480),(480,832)):
        raise ValueError("動作と出力サイズを指定してください。")
    req = Request(prompt,None,seconds,24,str(output),size=size,engine=engine,seed=seed,
                  crf=14,reference=str(reference))
    def write(tmp):
        generate(req,tmp,check,lambda title,detail:progress(f"{title}  {detail}"))
        require_decodable_video(tmp)
        check()
    return Path(save_video(output, write, check=check))
