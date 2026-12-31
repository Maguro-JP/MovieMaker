"""動画の途中や終わりで、絵を何秒か止めて見せる。

止める所の 1 コマを画像にして、静止画の場面として並びに足す。長さ・字幕・並びを、ふつうの素材と同じに画面でもチャットでも直せるようにするため。
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re
import tempfile
import unicodedata
from dataclasses import dataclass, replace

from .atomic_output import atomic_output
from .chat_commands import split_through
from .cutting import HELD_NAME, Clip, before_joint, reading, run_ffmpeg
from .media_check import source_color
from .pipeline import ffmpeg_run
from .save_location import work_folder

SECONDS = 2
FOLDER = "止めた絵"
MADE = re.compile(HELD_NAME+r".* [0-9a-f]{10}(?: bt709| bt2020)?\.png")  # 片付けが、このアプリの作った物と言い切るための名前
LONGEST = 60
_EDGE = 50  # 分けた区間に残す最短（ミリ秒）。Clip.split と同じ
_NOTHING = "何も変更していません。"

_NUMBER = r"\d{1,4}(?:\.\d{1,2})?"
_CLIP = r"(?:(?P<clip>\d{1,3})番目?(?:の(?:場面|クリップ|シーン|カット|動画|映像))?|(?P<last>最後の(?:場面|クリップ|シーン|カット)))"
_END = "(?:最後|終わり|おわり|ラスト|末尾)"
_PLACE = (f"(?:(?:動画|映像|全体)の)?(?:{_CLIP}(?:の(?P<tail>{_END}))?|{_CLIP.replace('<clip>', '<clip2>').replace('<last>', '<last2>')}の(?P<inside>{_NUMBER})秒"
          f"|(?P<at>{_NUMBER})秒|(?P<end>一番{_END}|{_END})|(?P<here>ここ|今の(?:ところ|所|位置|コマ|絵|場面)|この(?:場面|ところ|所|コマ|絵|位置)))"
          "(?:の(?:ところ|とこ|所|位置|時点|コマ|絵|画面|場面|映像|シーン)|目|地点|時点)*")
_STOP = ("(?:止め(?:た(?:まま)?(?:にし)?|る(?:ように)?(?:し)?)?|静止(?:させ|し)|一時停止(?:させ|し)|停止(?:させ|し)|ストップ(?:させ|し)|フリーズ(?:させ|し)|止ま(?:る(?:ように)?し|らせ)"
         "|(?:静止画|止め絵|止まった絵)に(?:し|変え))")
_ASK = re.compile(f"(?:{_PLACE}(?:で|を|に|は|だけ)*)?(?:(?P<what>絵|画面|映像|動画|動き|コマ)(?:を|が|は)?)?"
                  f"(?:(?P<seconds>{_NUMBER})秒(?:間)?(?:くらい|ぐらい|ほど|だけ)?)?(?:(?P<what2>絵|画面|映像|動画|動き|コマ)(?:を|が|は)?)?"
                  f"{_STOP}(?:て(?:おい)?|たい|といて)?(?:ほしい|欲しい|みて|見せて)?(?:(?:くだ|下)さい|お願い(?:します)?|です)?[。!]*")


@dataclass(frozen=True)
class Hold:
    """止める所。number は場面の番号（0 は選んでいる場面、-1 は最後の場面）、second は秒（None は終わり）。here は、いまの再生位置。

    whole なら、second は場面ではなく動画の全体で数える。"""
    number: int = 0
    second: float | None = None
    whole: bool = False
    here: bool = False
    seconds: float = SECONDS


def read(text):
    """絵を止める頼みなら Hold、そうでなければ None。"""
    if len(text) > 60:
        return None
    m = _ASK.fullmatch(re.sub(r"[\s、,]", "", unicodedata.normalize("NFKC", text)))
    if not m:
        return None
    seconds = float(m["seconds"] or SECONDS)
    if m["clip"] or m["last"]:
        return Hold(int(m["clip"] or -1), seconds=seconds)
    if m["inside"]:
        return Hold(int(m["clip2"] or -1), float(m["inside"]), seconds=seconds)
    if m["at"]:
        # 「3秒止めて」は長さで、「3秒で止めて」は場所
        if not m["seconds"] and not m["what"] and not m["what2"] and not re.search("秒(?:の|目|地点|時点|で)", m[0]):
            return Hold(here=True, seconds=float(m["at"]))
        return Hold(second=float(m["at"]), whole=True, seconds=seconds)
    if m["end"]:
        return Hold(-1, seconds=seconds)
    if m["here"] or m["seconds"] or "絵" in (m["what"], m["what2"]):
        return Hold(here=True, seconds=seconds)
    return None  # 「止めて」「動画を止めて」だけでは、再生や生成を止める話かもしれない


def beside_others(text):
    """絵を止める頼みが、ほかの直しと並んでいるか。止める方だけを黙って落とさないために見る。"""
    parts = [part for part in re.split("(?<=て)、?|[、。\n]", text) if part.strip()] if len(text) <= 200 else []
    return len(parts) > 1 and any(map(read, parts))


def _keep(name, write, place=FOLDER, what="止めた絵"):
    """画像か動画を、アプリの置き場に残す。編集を保存して、あとで開いても使えるようにする。"""
    from .gpu_setup import data_root
    for folder in filter(None, (data_root(), Path(tempfile.gettempdir()) / "MovieMaker")):
        path = folder / place / name
        if path.is_file():
            try:
                os.utime(path)  # また使い始めた物を、片付けが古い物として出さないように
            except OSError:
                pass
            return str(path)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic_output(path, write, path.suffix)
            return str(path)
        except InterruptedError:
            raise  # 中止は OSError の仲間。保存できなかったことにして、別の置き場で作り直さない
        except OSError:
            continue
    raise ValueError(f"{what}を保存できませんでした。ディスクの空きを確かめて、もう一度試してください。"+_NOTHING)


def _matrix(path, color):
    """動画の色の持ち方（行列）を、画像の名前の終わりに付ける文にする。cutting.held_color が読む。"""
    if "bt709" in color:
        return " bt709"
    header = ffmpeg_run(["-nostdin", "-hide_banner", "-i", str(path)], capture_output=True, timeout=15).stderr.decode(errors="replace")
    found = re.search(r"Video: [^\n]*?(?:yuv|nv|p0|p2)\w*\((?:\w+, )?(bt709|bt2020)", header)
    return f" {found[1]}" if found else ""


def picture(clip, point, fps, stopped=lambda: False):
    """clip の point（素材の先頭からのミリ秒）に映っているコマを、画像にした場所。"""
    source = Path(clip.path).resolve(strict=True)
    info = os.stat(source)
    mark = hashlib.sha1(f"{source}|{info.st_size}|{info.st_mtime_ns}|{point}".encode("utf-8", "replace")).hexdigest()[:10]
    color = source_color(source)
    clip = before_joint(replace(clip, path=str(source), end=max(clip.end, point)+1000, speed=1))

    def write(target):
        with work_folder("still-") as folder:
            args, timing, _ = reading(clip, point/1000, fps, alone=True)
            shot = Path(folder) / "still.png"
            run_ffmpeg([*args, "-i", clip.path, "-vf", f"{color and color+','}{timing},scale=flags=accurate_rnd+full_chroma_int,format=rgb24",
                        "-frames:v", "1", str(shot)], stopped)
            if not shot.is_file():
                raise ValueError("止める所の絵を読み込めません。少し前の位置で、もう一度試してください。"+_NOTHING)
            Path(target).write_bytes(shot.read_bytes())
    return _keep(f"{HELD_NAME}{source.stem[:40].rstrip(' .')} {mark}{_matrix(source, color)}.png", write)


def _faded(clip, first, last):
    """フェードを、止める前と同じ始めと終わりにだけ残す。"""
    sides = [side for side, here in (("in", first), ("out", last)) if here and clip.fade and clip.fade_side in ("", side)]
    return {"fade": bool(sides), "fade_side": "" if len(sides) == 2 else "".join(sides)}


def _place(movie, row, point, hold):
    """止める場面の番号（0 から）と、素材の先頭からのミリ秒。"""
    count = len(movie.clips)
    if not count:
        raise ValueError("素材を追加してください。")
    if hold.here:
        return row, point
    if hold.whole:
        left = hold.second
        for at, clip in enumerate(movie.clips):
            if left < clip.duration or at == count-1 and left <= clip.duration+.05:
                return at, min(clip.end, clip.start+round(left*clip.speed*1000))
            left -= clip.duration
        raise ValueError(f"動画の長さは {sum(c.duration for c in movie.clips):.1f} 秒です。その中の秒を書いてください。"+_NOTHING)
    at = count-1 if hold.number == -1 else hold.number-1
    if not 0 <= at < count:
        raise ValueError(f"{hold.number}番のクリップはありません。いまは {count} つです。"+_NOTHING)
    clip = movie.clips[at]
    if hold.second is None:
        return at, clip.end
    if hold.second > clip.duration+.05:
        raise ValueError(f"{at+1}番の長さは {clip.duration:.1f} 秒です。その中の秒を書いてください。"+_NOTHING)
    return at, min(clip.end, clip.start+round(hold.second*clip.speed*1000))


def add(movie, row, point, hold, stopped=lambda: False, stage=lambda text: None):
    """絵を止めた動画、返事、選んでおく番号を返す。row と point は、画面で選んでいる場面と再生位置。"""
    if not .1 <= hold.seconds <= LONGEST:
        raise ValueError(f"止める長さは、0.1〜{LONGEST} 秒で書いてください。"+_NOTHING)
    at, point = _place(movie, row, point, hold)
    clip, clips, long = movie.clips[at], list(movie.clips), round(hold.seconds*1000)
    if clip.still:
        end = min(clip.length, clip.end+round(long*clip.speed))
        clips[at] = replace(clip, end=end)
        return replace(movie, clips=tuple(clips)), f"{at+1}番は画像なので、長さを {clips[at].duration:.1f} 秒に伸ばしました。戻すときは「元に戻す」を押してください。", at
    stage("止める所の絵を読み込んでいます")
    step = max(1, round(clip.speed*1000/movie.fps))
    ends, starts = point > clip.end-_EDGE, point < clip.start+_EDGE
    # 終わりで止めるときは、最後に映る 1 コマを使う。終わりの時刻のコマは、もう映らない
    shown = max(clip.start, clip.end-step) if ends else clip.start if starts else point
    still = replace(clip, path=picture(clip, shown, movie.fps, stopped), length=600000, start=0, end=long, speed=1, audio=False,
                    halves="", fade_through=False, join="カット", steady=False, denoise=False)
    if ends:
        parts = [replace(clip, **_faded(clip, True, False)), replace(still, **_faded(clip, False, True))]
    elif starts:
        parts = [replace(still, join=clip.join, **_faded(clip, True, False)), replace(clip, join="カット", fade_through=False, **_faded(clip, False, True))]
    else:
        first, second = split_through(clip, point)
        parts = [replace(first, **_faded(clip, True, False)), replace(still, fade=False, fade_side=""), replace(second, fade_through=False, **_faded(clip, False, True))]
    clips[at:at+1] = parts
    chosen = at+(0 if starts and not ends else 1)
    where = "終わり" if ends else "始め" if starts else f"{(point-clip.start)/clip.speed/1000:.1f} 秒の所"
    shaken = "手ぶれを補正した場面なので、止まる所で絵の大きさが少し変わります。" if clip.steady else ""
    return replace(movie, clips=tuple(clips)), (f"{at+1}番の{where}で、絵を {hold.seconds:g} 秒止めました（{chosen+1}番）。止まっている間、元の動画の音は流れません。{shaken}"
                                                f"長さは「{chosen+1}番を3秒にして」のように直せます。"), chosen
