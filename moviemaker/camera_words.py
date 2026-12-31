"""「カメラが後ろから追いかける」のような、写し方だけを書いた句を、決めた英語にする。

そのまま訳すと The camera runs behind us（カメラが走る）になり、カメラが映った絵か、無い人が増えた絵になる。
句の全体が写し方のときだけ直す。「カメラを持つ少女」のような、カメラの映る指示は変えない。"""
import re

_SLOW = "(?P<slow>ゆっくり(?:と)?|ゆったり(?:と)?|少しずつ|だんだん(?:と)?|徐々に|じわじわ(?:と)?|静かに|そっと)?"
_CAMERA = "(?:カメラ|視点|画面|映像)"
_WHOM = "(?:(?:彼|彼女|それ|被写体|人物|主人公)[をにの])?"


def _to(*verbs):
    """動きを表す語の、言い切り・て・ていく などの形。"""
    return "(?:" + "|".join(verbs) + ")(?:て(?:いく|行く|くる|来る|いる|る|ほしい|ください)?|で(?:いく|行く|くる|来る|いる|る)?)?と?"


_FOLLOW = _to("追いかける", "追いかけ", "追う", "追っ", "追従する", "追従し", "ついていく", "ついて行く", "ついていっ", "付いていく", "追跡する", "追跡し")
_NEAR = _to("近づく", "近づい", "近付く", "近付い", "寄る", "寄っ", "迫る", "迫っ")
_AWAY = _to("引く", "引い", "遠ざかる", "遠ざかっ", "離れる", "離れ", "下がる", "下がっ")
_ROUND = _to("回り込む", "回り込ん", "回る", "回っ", "一周する", "一周し", "回転する", "回転し", "旋回する", "旋回し")
_MOVE = _to("動く", "動い", "移動する", "移動し", "流れる", "流れ", "パンする", "パンし", "振る", "向く", "向い", "スライドする", "スライドし")
_UP = _to("上がる", "上がっ", "上昇する", "上昇し", "昇る", "昇っ")
_DOWN = _to("下りる", "下り", "降りる", "降り", "下降する", "下降し")
_TILTED = r"(?:に|へ|の方へ|の方に|方向に)"

# (写し方, 英語)。{slowly} は、ゆっくり と書いてあるときだけ slowly になる。
# カメラと書いてある句だけに当てる。「後ろから追いかける」だけでは、人の動きかもしれない
_MOVES = tuple((re.compile(rf"{_CAMERA}[がはを]{_SLOW}{said}{_SLOW.replace('slow', 'late')}(?:{moves})"), english) for said, moves, english in (
    ("(?:後ろ|うしろ|背後|後方)(?:から|を)", _FOLLOW, "the camera {slowly} follows from behind"),
    ("(?:横|真横)(?:から|を)", _FOLLOW, "the camera {slowly} follows from the side"),
    ("(?:正面|前)から", _FOLLOW, "the camera {slowly} follows from the front"),
    (f"右{_TILTED}", _MOVE, "the camera {slowly} pans right"), (f"左{_TILTED}", _MOVE, "the camera {slowly} pans left"),
    (f"上{_TILTED}", _MOVE, "the camera {slowly} moves up"), (f"下{_TILTED}", _MOVE, "the camera {slowly} moves down"),
    (f"前{_TILTED}", _MOVE, "the camera {slowly} moves forward"), (f"(?:後ろ|うしろ){_TILTED}", _MOVE + "|" + _AWAY, "the camera {slowly} moves back"),
    ("横(?:に|へ)", _MOVE, "the camera {slowly} moves sideways"),
))
_CAMERA_MOVES = tuple((re.compile(rf"{_CAMERA}[がはを]{_WHOM}{_SLOW}(?:{moves})"), english) for moves, english in (
    (_FOLLOW, "the camera {slowly} follows"), (_NEAR, "the camera {slowly} moves closer"), (_AWAY, "the camera {slowly} pulls back"),
    ("(?:周り|まわり|周囲)を" + _SLOW.replace("slow", "late") + _ROUND + "|" + _ROUND, "the camera {slowly} circles around"),
    (_to("ズームインする", "ズームインし", "ズームアップする", "ズームアップし"), "the camera {slowly} zooms in"),
    (_to("ズームアウトする", "ズームアウトし"), "the camera {slowly} zooms out"),
    (_UP, "the camera {slowly} rises"), (_DOWN, "the camera {slowly} descends"),
    ("(?:固定(?:で|する|して|した(?:まま)?)?|動か(?:ない|さない|ず|さず)(?:で)?|止め(?:たまま|て))", "static camera"),
    ("(?:手持ち|手ぶれ(?:あり)?)(?:で|風)?", "handheld camera"),
    ("(?:揺れる|揺れて(?:いる|る)?|ぶれる)", "shaky handheld camera")))
_STILL = tuple((re.compile(said), english) for said, english in (
    ("(?:固定カメラ|定点(?:カメラ)?|カメラ固定)(?:で(?:撮る|撮影(?:する)?|撮って|映す)?)?", "static camera"),
    ("手持ち(?:カメラ)?(?:で(?:撮る|撮影(?:する)?|撮って|映す)?)", "handheld camera"),
    ("(?:カメラ|画面|映像)の手ぶれ(?:あり)?", "shaky handheld camera"),
    ("構図は(?:下|足元|地面)から見上げ(?:る|た)(?:感じ)?(?:で)?|(?:下|足元|地面)から見上げ(?:る|た)(?:構図|アングル|視点)(?:で)?", "low angle shot"),
    ("構図は上から見下ろ(?:す|した)(?:感じ)?(?:で)?|上から見下ろ(?:す|した)(?:構図|アングル|視点)(?:で)?", "high angle shot"),
    ("(?:構図は|カメラは|アングルは)(?:ローアングル|煽り|あおり|下から)(?:で)?", "low angle shot"),
    ("(?:構図は|カメラは)(?:引き|全景|遠景)(?:で|の(?:映像|画|絵)(?:で)?)?", "wide shot"),
    ("(?:引き|全景)の(?:映像|画|絵|構図|ショット)(?:で)?", "wide shot"),
    ("(?:構図は|カメラは)(?:寄り|アップ|クローズアップ)(?:で|の(?:映像|画|絵)(?:で)?)?", "close-up"),
    ("寄りの(?:映像|画|絵|構図|ショット)(?:で)?", "close-up"),
    ("(?:構図は)?(?:一人称|主観)(?:視点|の映像|カメラ)?(?:で)?", "first-person view"),
    ("(?:構図は)?(?:肩越し|肩ごし)(?:の(?:構図|ショット|視点|アングル))?(?:で|から)?", "over-the-shoulder shot"),
    ("背景(?:は|を)?(?:少し|大きく)?(?:ぼか(?:す|して|した)|ぼけ(?:る|て(?:いる|る)?|た)?|ボケ(?:る|て(?:いる|る)?)?)", "blurred background"),
    ("(?:構図は)?手元(?:だけ|の[どド]?アップ|のクローズアップ|を?アップ)?(?:で|を映す|を写す)?", "close-up of the hands"),
    ("(?:構図は)?(?:足元|足もと)(?:だけ|の[どド]?アップ|のクローズアップ|を?アップ)?(?:で|を映す|を写す)?", "close-up of the feet")))
_WORD = re.compile(r"[^、。\n]+")
# 句の頭に書いた写し方。「ローアングルで車が走る」は、The car runs at the low angle になる
_LEAD = tuple((re.compile(rf"^{said}(?=[^、。]*(?:[がはを]|する$))"), english) for said, english in (
    ("(?:ローアングル|煽り)(?:で|から)", "low angle shot"), ("ハイアングル(?:で|から)", "high angle shot"), ("(?:俯瞰|空撮)で", "aerial view"),
    ("手持ちカメラで", "handheld camera"), ("(?:固定カメラ|定点カメラ)で", "static camera"), ("(?:一人称視点|主観視点)で", "first-person view"),
    ("(?:引き|全景)(?:の(?:映像|画|絵|構図))?で", "wide shot")))
# カメラが少女にゆっくり近づく: 名前は翻訳モデルが訳し、動きだけを英語にする
_TOWARD = re.compile(rf"{_CAMERA}[がは]{_SLOW}(?P<x>[^、。がはをに]{{1,20}}?)(?:に|へ){_SLOW.replace('slow', 'late')}{_NEAR}")
_AROUND = re.compile(rf"{_CAMERA}[がは]{_SLOW}(?P<x>[^、。がはをに]{{1,20}}?)の(?:周り|まわり|周囲)を{_SLOW.replace('slow', 'late')}{_ROUND}")
_BEHIND = re.compile(rf"{_CAMERA}[がは]{_SLOW}(?P<x>[^、。がはをに]{{1,20}}?)を(?:(?:後ろ|うしろ|背後)から)?{_SLOW.replace('slow', 'late')}{_FOLLOW}")
_FACE = re.compile("(?P<who>.{1,20}[がは])(?:顔|表情)の[どド]?アップで(?P<does>.{1,20}[うくぐすつぬぶむるただ])")
_BACKLIT = re.compile("逆光の中(?:に|で)(?=.)")


def _shot(clause):
    for pattern, english in _MOVES + _CAMERA_MOVES:
        if found := pattern.fullmatch(clause):
            return english.replace("{slowly} ", "slowly " if any(found.groupdict().values()) else "")
    return next((english for pattern, english in _STILL if pattern.fullmatch(clause)), None)


def directed(text):
    """写し方だけの句を、英語にした文。ほかの句は、そのまま返す。"""
    if len(text) > 2000:
        return text

    def one(found):
        clause = found[0]
        if len(clause) > 60:
            return clause
        if english := _shot(clause):
            return english
        for pattern, move in ((_TOWARD, "moves closer"), (_AROUND, "circles around"), (_BEHIND, "follows")):
            if known := pattern.fullmatch(clause):
                return f"{known['x']}、the camera {'slowly ' if known['slow'] or known['late'] else ''}{move}"
        if face := _FACE.fullmatch(clause):
            return f"{face['who']}{face['does']}、head and shoulders"
        if (lit := _BACKLIT.sub("", clause)) != clause:
            return f"{lit}、backlit"
        for pattern, english in _LEAD:
            if lead := pattern.match(clause):
                return f"{clause[lead.end():]}、{english}"
        return clause
    return _WORD.sub(one, text)
