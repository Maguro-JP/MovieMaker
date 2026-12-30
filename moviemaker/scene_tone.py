"""場面ごとに違う明るさと色の濃さを測り、そろえる。

AI で場面を分けて作った動画は、場面ごとに明るさと色の濃さが変わりやすい。決まった明るさには合わせず、動画の中のまん中の明るさに寄せる。
"""
from __future__ import annotations

import math
import re
import subprocess
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path

from .cutting import BLACK_NAME, held, held_color
from .media_check import source_color
from .pipeline import BT709_FILTER, ffmpeg_start

SIDE = 48  # 測るときの絵の 1 辺（画素）
LOOKS = 8  # 1 つの場面から見るコマの数
BLACK, WHITE = 16, 235  # 映像の黒と白の値
MOST = 1.3  # 明るさを変える倍率の上限。夜の場面を昼にはしない
RICH = 1.2  # 色の濃さを変える倍率の上限
NEAR = 1.04  # これより小さい差は見分けにくいので、変えない
DARK = 6  # 黒との差がこれより小さい場面は、文字だけの黒い画面とみて、触らない
GRAY = 2.5  # 色の濃さがこれより小さい場面は、白黒とみて、色を触らない
SAME = 9  # 隣り合う場面の、境目の 2 コマの差がこれより小さければ、分けただけの続きとみる
_NOTHING = "何も変更していません。"

_ALL = "(?:(?:全部|全て|すべて|全体|各|それぞれ)の?|(?:クリップ|場面|シーン|カット|動画|映像)(?:ごと|同士|どうし|間)?(?:の|に|で)?)*"
_WHAT = "(?:明るさ|色味|色合い|色調|色の濃さ|色|トーン|見た目|画面の感じ)"
_WHY = "(?:(?:が|は|も)?(?:バラバラ|ばらばら|まちまち|違う|違って(?:い)?る|不揃い|ふぞろい)(?:だ|な)?(?:から|ので|んで|の))"
_SAME = "(?:そろえ|揃え|統一し|均一にし|一定にし|合わせ|(?:同じ|おなじ)(?:くらい|ぐらい|感じ)?(?:の明るさ)?にし|(?:そろう|揃う)ようにし)"
_ASK = re.compile(f"{_ALL}{_WHAT}(?:(?:と|や|、){_WHAT})?(?:{_WHY}?(?:を|は|が)?{_ALL}(?:自動で|自動的に|だいたい|大体|なるべく)?{_SAME}|の?(?:差|ばらつき|バラつき|バラツキ)を(?:なくし|無くし|減らし))"
                  "(?:て|たい|といて|てほしい|て欲しい)(?:(?:くだ|下)さい|お願い(?:します)?|です)?[。!]*")


def asks(text):
    """「明るさをそろえて」「場面ごとの色味を統一して」のような、場面の見た目をそろえるだけの頼みか。"""
    return len(text) <= 60 and bool(_ASK.fullmatch(re.sub(r"[\s、,]", "", unicodedata.normalize("NFKC", text))))


@dataclass
class Tone:
    light: float  # 黒からの明るさの平均
    high: float  # 黒からの、明るい所（上から 1%）の値
    rich: float  # 色の濃さの平均
    first: bytes  # 最初と最後のコマ（明るさ、色の 2 枚の順）
    last: bytes


def _measured(clip, stopped):
    """いまの効果を掛けた絵を、小さくして数コマ読む。読めなければ None。"""
    color = held_color(clip) if held(clip) else "" if clip.still else source_color(clip.path)
    chain = [*([color] if color else []), f"scale={SIDE}:{SIDE}:flags=area", clip.filters()]
    seconds = (clip.end-clip.start)/1000
    where = []
    if not clip.still:
        where = ["-ss", f"{clip.start/1000:.3f}", "-t", f"{seconds:.3f}"]
        chain.append(f"fps={LOOKS/seconds:.6f}")
        if seconds > 30:
            where = ["-skip_frame", "nokey", *where]  # 長い素材は、飛び飛びに読んで待たせない
    chain += [BT709_FILTER, f"scale={SIDE}:{SIDE}", "format=yuv444p"]
    process = ffmpeg_start(["-v", "error", "-nostdin", *where, "-i", str(clip.path), "-map", "0:v:0", "-an", "-vf", ",".join(chain),
                            *(["-frames:v", "1"] if clip.still else []), "-f", "rawvideo", "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    looks, size = [], SIDE*SIDE*3
    try:
        while len(data := process.stdout.read(size)) == size:
            if stopped():
                raise RuntimeError("中止しました。")
            looks.append(data)
    finally:
        if stopped():
            process.kill()
        process.stdout.close()
        process.wait()
    if not looks:
        return None
    # 画面のプログラムには numpy を入れていないので、小さい絵を、そのまま数える
    area = SIDE*SIDE
    light = sorted(max(0, value-BLACK) for look in looks for value in look[:area])
    rich = sum(math.hypot(u-128, v-128) for look in looks for u, v in zip(look[area:area*2], look[area*2:]))
    return Tone(sum(light)/len(light), light[len(light)*99//100], rich/len(light), looks[0], looks[-1])


def _apart(a, b):
    """2 コマの差の平均。"""
    return sum(abs(x-y) for x, y in zip(a, b))/len(a)


def _groups(movie, found):
    """1 続きの映像を分けただけの所は、切れ目で明るさが跳ばないように、同じ組にして同じだけ変える。"""
    groups = []
    for at in sorted(found):
        if groups and groups[-1][-1] == at-1:
            a, b = movie.clips[at-1:at+1]
            if (a.path == b.path and a.end == b.start or held(a) or held(b)) and _apart(found[at-1].last, found[at].first) < SAME:
                groups[-1].append(at)
                continue
        groups.append([at])
    return groups


def _middle(values):
    order = sorted(values)
    half = len(order)//2
    return order[half] if len(order) % 2 else (order[half-1]*order[half])**.5


def _lit(clip, gain, rich):
    """黒を動かさずに明るさを gain 倍にした設定。色の濃さは rich 倍になる。いまの明るさ・コントラスト・彩度の続きとして掛ける。"""
    black = BLACK/255
    base = .5+clip.brightness/100
    return replace(clip, brightness=max(-100, min(100, round((gain*(base-black)+black-.5)*100))),
                   contrast=max(0, min(200, round(clip.contrast*gain))), saturation=max(0, min(200, round(clip.saturation*gain*rich))))


def even(movie, stopped=lambda: False, stage=lambda text: None):
    """明るさと色の濃さをそろえた動画と、返事を返す。"""
    found = {}
    for at, clip in enumerate(movie.clips):
        if Path(clip.path).name == BLACK_NAME:
            continue
        stage(f"明るさを測っています（{at+1}/{len(movie.clips)}）")
        tone = _measured(clip, stopped)
        if tone and tone.light > DARK:
            found[at] = tone
    groups = _groups(movie, found)
    if len(groups) < 2:
        raise ValueError("明るさをそろえるには、違う場面が 2 つ以上要ります。"+_NOTHING+"1 つの場面の明るさは「明るくして」「少し暗くして」で変えられます。")
    def weighed(group, name):
        spans = [movie.clips[at].duration for at in group]
        return sum(getattr(found[at], name)*span for at, span in zip(group, spans))/sum(spans)
    lights, colors = ([weighed(group, name) for group in groups] for name in ("light", "rich"))
    vivid = [value for value in colors if value > GRAY]
    goal, richness = _middle(lights), _middle(vivid) if vivid else 0
    clips, changed, short = list(movie.clips), [], []
    for group, light, color in zip(groups, lights, colors):
        wanted = goal/light
        most = max(1, min(MOST, (WHITE-BLACK)/max(found[at].high for at in group)))  # 明るい所を白くつぶさない
        gain = min(most, max(1/MOST, wanted))
        rich = min(RICH, max(1/RICH, richness/color)) if color > GRAY else 1
        if max(wanted/gain, gain/wanted) > 1.15:
            short += [at+1 for at in group]
        gain, rich = (value if max(value, 1/value) > NEAR else 1 for value in (gain, rich))
        if gain == rich == 1:
            continue
        said = [words for words, on in (("明るく" if gain > 1 else "暗く", gain != 1), ("色を濃く" if rich > 1 else "色を薄く", rich != 1)) if on]
        for at in group:
            clips[at] = _lit(clips[at], gain, rich)
            if clips[at] != movie.clips[at]:
                changed.append(f"{at+1}番を{'、'.join(said)}")
    left = f"{'、'.join(map(str, short[:5]))}{'番など' if len(short) > 5 else '番'}は、差が大きいので、少しだけ寄せました。" if short and changed else ""
    if not changed:
        raise ValueError("明るさと色の濃さは、もうそろっています。"+_NOTHING)
    return replace(movie, clips=tuple(clips)), (f"場面の明るさと色の濃さをそろえました（{'／'.join(changed[:5])}{f'／ほか {len(changed)-5} 本' if len(changed) > 5 else ''}）。"
                                                f"{left}赤みや青みは変えていません。戻すときは「元に戻す」を押してください。")
