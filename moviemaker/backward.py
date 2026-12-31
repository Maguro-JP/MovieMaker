"""場面を逆再生する。逆再生を続けて足し、行って戻る動き（往復）にもする。

逆から並べた動画を別のファイルにして、その場面と入れ替える。長さ・字幕・色・並びを、ふつうの素材と同じに直せるようにするため。
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re
import shutil
import unicodedata
from dataclasses import dataclass, replace

from .cutting import GLIDES, before_joint, reading, run_ffmpeg
from .freeze import _faded, _keep, _matrix
from .media_check import source_color
from .save_location import work_folder

FOLDER = "逆再生"
MADE = re.compile(r"逆再生 .* [0-9a-f]{10}\.mp4")  # 片付けが、このアプリの作った物と言い切るための名前
LONGEST = 120  # 1 つの場面の長さの上限（秒）。これより長いと、作業用のディスクと時間が大きくなる
_MEMORY = 200_000_000  # 逆に並べるコマは全部メモリーに載るので、この大きさまでに分けて並べる
_NOTHING = "何も変更していません。"

_WHERE = ("(?:(?:(?P<number>\\d{1,3})番目?(?:の(?:場面|クリップ|シーン|カット|動画|映像))?|(?P<last>最後の(?:場面|クリップ|シーン|カット))"
          "|(?P<whole>(?:この|今の)?(?:動画|映像|作品)(?:の?(?:全体|全部))?|全体|全部(?:の(?:場面|クリップ|シーン))?|(?:すべて|全て)(?:の(?:場面|クリップ|シーン))?)"
          "|(?:この|今の|選んだ|選んでいる)(?:場面|クリップ|シーン|カット))(?:を|は|が|だけ)*)?")
_LIKE = "(?:みたいに|のように|風に|っぽく)"
_BACK = (f"(?:逆(?:再生|回し)(?:に|で|を)?(?:し|させ|変え|再生し|流し|見せ|かけ)?|(?:巻き?戻し|まきもどし){_LIKE}?(?:逆から|後ろから)?(?:再生し|見せ|流し)"
         f"|(?:巻き?戻し|まきもどし){_LIKE}し|(?:逆|後ろ|うしろ|終わり|最後)から(?:再生し|流し|見せ))")
_ROUND = (f"(?:往復(?:さ?せ|し|再生(?:に)?し|する(?:ように)?し)|行(?:ったり来たり|きつ戻りつ)(?:さ?せ|し|する(?:ように)し)|行って(?:から)?(?:戻(?:る|ってくる)|帰(?:る|ってくる))(?:ように|動きに)し"
          f"|ブーメラン(?:動画|再生)?(?:に|{_LIKE})?し|逆再生(?:で|して)(?:元に)?(?:戻し|戻る(?:ように)?し))")
_ASK = re.compile(f"{_WHERE}(?:(?P<round>{_ROUND})|{_BACK})(?:て|たい)?(?:ほしい|欲しい|みて)?(?:(?:くだ|下)さい|お願い(?:します)?|です)?[。!]*")


@dataclass(frozen=True)
class Turn:
    """逆再生の頼み。number は場面の番号（0 は選んでいる場面、-1 は最後の場面）。whole は動画の全体。there_and_back は、行って戻る。"""
    number: int = 0
    whole: bool = False
    there_and_back: bool = False


def read(text):
    """逆再生か往復の頼みなら Turn、そうでなければ None。"""
    if len(text) > 60:
        return None
    m = _ASK.fullmatch(re.sub(r"[\s、,]", "", unicodedata.normalize("NFKC", text)))
    if m and m["number"] and not int(m["number"]):
        raise ValueError(f"0番のクリップはありません。番号は 1 から始まります。{_NOTHING}")
    return Turn(int(m["number"] or 0) if not m["last"] else -1, bool(m["whole"]), bool(m["round"])) if m else None


def _rate(clip, fps):
    """逆再生の動画のコマ数。ゆっくり見せる場面のコマを減らさないように、素材のコマ数が多ければ、それに合わせる。"""
    return max(fps, min(60, clip.source_fps or 0))


def file(clip, fps, stopped=lambda: False, stage=lambda text: None):
    """clip の使っている区間を、逆から並べた動画の場所。"""
    source = Path(clip.path).resolve(strict=True)
    info = os.stat(source)
    mark = hashlib.sha1(f"{source}|{info.st_size}|{info.st_mtime_ns}|{clip.start}|{clip.end}|{fps}".encode("utf-8", "replace")).hexdigest()[:10]
    color = source_color(source)
    # 色の持ち方を書いておく。書かないと、読むときに大きさから推し量られて、逆再生の所だけ色が変わる
    matrix = {" bt709": "bt709", " bt2020": "bt2020nc"}.get(_matrix(source, color), "smpte170m")
    size = re.match(r"(\d+)\D+(\d+)", clip.source_size)
    pixels = int(size[1])*int(size[2]) if size else 3840*2160
    count = max(8, min(60, int(_MEMORY/(pixels*1.5))))
    clip = before_joint(replace(clip, path=str(source), speed=1))

    def write(target):
        with work_folder("back-") as folder:
            folder = Path(folder)
            args, timing, _ = reading(clip, clip.start/1000, fps, alone=True)
            run_ffmpeg([*args, "-i", clip.path, "-vf", f"{timing},scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p,setparams=colorspace={matrix}", "-an",
                        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "8", "-g", str(count), "-keyint_min", str(count), "-sc_threshold", "0",
                        "-f", "segment", "-segment_time", "0.001", "-reset_timestamps", "1", str(folder/"a%05d.mp4")], stopped)
            parts = sorted(folder.glob("a*.mp4"), reverse=True)
            if not parts:
                raise ValueError("逆再生にする映像を読み込めませんでした。"+_NOTHING)
            for at, part in enumerate(parts):
                if len(parts) > 3:
                    stage(f"逆再生の動画を作っています（{at*100//len(parts)}%）")
                run_ffmpeg(["-i", str(part), "-vf", "reverse", "-c:v", "libx264", "-preset", "veryfast", "-crf", "14", "-bf", "0", str(folder/f"b{at:05}.mp4")], stopped)
                part.unlink()
            (folder/"list.txt").write_text("".join(f"file 'b{at:05}.mp4'\n" for at in range(len(parts))), encoding="utf-8")
            run_ffmpeg(["-f", "concat", "-i", "list.txt", "-c", "copy", "whole.mp4"], stopped, str(folder))
            shutil.copyfile(folder/"whole.mp4", target)
    return _keep(f"逆再生 {source.stem[:40].rstrip(' .')} {mark}.mp4", write, FOLDER, "逆再生の動画")


def _turned(clip, fps, stopped, stage):
    """逆再生にした場面。元の音は逆から流すと聞き取れないので、入れない。"""
    if clip.still:
        return clip
    if clip.end-clip.start > LONGEST*1000:
        raise ValueError(f"逆再生にできるのは、1 つの場面で {LONGEST} 秒までです。{_NOTHING}「2つに分ける」で短く分けてから、番号で送ってください。")
    rate = _rate(clip, fps)
    long = clip.end-clip.start
    return replace(clip, path=file(clip, rate, stopped, stage), length=long, start=0, end=long, audio=False, halves="", source_fps=rate)


def _mirror(clips, made):
    """並びを逆にする。つなぎ方は場面の始めに付いているので、1 つずらして、同じ境目に付け直す。"""
    out = []
    for at in range(len(clips)-1, -1, -1):
        after = clips[at+1] if at+1 < len(clips) else None
        side = {"in": "out", "out": "in"}.get(clips[at].fade_side, "")
        out.append(replace(made[at], fade_side=side, halves="", join=after.join if after else "カット", overlap_ms=after.overlap_ms if after else 350,
                           fade_through=bool(after and after.fade_through)))
    return out


def apply(movie, row, turn, stopped=lambda: False, stage=lambda text: None):
    """逆再生にした動画、返事、選んでおく番号を返す。row は、選んでいる場面。"""
    count = len(movie.clips)
    at = count-1 if turn.number == -1 else turn.number-1 if turn.number else row
    if not 0 <= at < count:
        raise ValueError(f"{turn.number}番のクリップはありません。いまは {count} つです。{_NOTHING}")
    first, last = (0, count) if turn.whole else (at, at+1)
    some = movie.clips[first:last]
    if all(clip.still for clip in some):
        raise ValueError(f"{'どの場面' if turn.whole and count > 1 else f'{at+1}番'}も画像で、動きがないので、逆再生にしても変わりません。{_NOTHING}")
    stage("逆再生の動画を作っています")
    made = [_turned(clip, movie.fps, stopped, stage) for clip in some]
    back = _mirror(some, made) if len(some) > 1 else [replace(made[0], fade_through=some[0].fade_through)]
    quiet = "逆再生の所には、元の動画の音は入りません。" if any(clip.audio for clip in some) else ""
    name = "動画の全体" if turn.whole and count > 1 else f"{at+1}番"
    if turn.there_and_back:
        go, turned = list(some), back
        go[-1] = replace(go[-1], halves="", **_faded(go[-1], len(go) == 1 or go[-1].fade_side != "out", False))
        head = turned[0]
        # 折り返しの 1 コマを 2 回映すと、そこで止まって見える
        step = 0 if head.still else min(round(1000/_rate(head, movie.fps)), head.end-50)
        # 近づいたあとは離れて、折り返しで大きさが飛ばないようにする
        swap = {GLIDES[1]: GLIDES[2], GLIDES[2]: GLIDES[1]}
        turned = [replace(clip, glide=swap.get(clip.glide, clip.glide)) for clip in turned]
        turned[0] = replace(turned[0], start=max(0, step), join="カット", fade_through=False, **_faded(turned[0], False, len(turned) == 1 or turned[0].fade_side != "in"))
        back = go+turned
        told = f"{name}を、行って戻る動きにしました。長さは {sum(c.duration for c in some):.1f} 秒から {sum(c.duration for c in back):.1f} 秒になりました。"
    else:
        if not turn.whole:
            back = [replace(back[0], join=some[0].join, overlap_ms=some[0].overlap_ms)]
        told = f"{name}を逆再生にしました。"
    return replace(movie, clips=(*movie.clips[:first], *back, *movie.clips[last:])), told+quiet+"戻すときは「元に戻す」を押してください。", first
