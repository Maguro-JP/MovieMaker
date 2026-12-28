"""クリップごとに違う音の大きさを測り、音量をそろえる。

決まった大きさには合わせない。動画の中のまん中の大きさに寄せるので、そろっている所はほとんど動かない。
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import replace

from .silence import RATE, STEP, levels, voiced

LOUDEST = 200  # 画面の音量の欄の上限（%）
FULL = 32767*.95  # これより大きい波は、音が割れる
ENOUGH = 2  # 音のある所がこの秒数より短いクリップは、同じ素材のほかのクリップとまとめて測る
NEAR = 1.12  # 約 1 dB。これより小さい差は聞き分けにくいので、変えない
LOWEST = 2  # 小さいクリップに合わせて、全体をどこまで下げてよいか（倍）
_NOTHING = "何も変更していません。"

_ALL = "(?:(?:全部|全て|すべて|全体|各|それぞれ)の?|(?:クリップ|場面|シーン|動画)(?:ごと|同士|どうし|間)?(?:の|に|で)?)*"
_WHAT = "(?:音量|音声?|声|ボリューム)(?:の(?:大きさ|大小|音量|ボリューム|レベル))?"
_WHY = "(?:(?:が|は|も)?(?:バラバラ|ばらばら|まちまち|違う|違って(?:い)?る|不揃い|ふぞろい)(?:だ|な)?(?:から|ので|んで|の))"
_SAME = "(?:そろえ|揃え|統一し|均一にし|平均化し|均等にし|一定にし|(?:同じ|おなじ)(?:くらい|ぐらい)?(?:の大きさ|の音量)?にし|(?:そろう|揃う)ようにし)"
_ASK = re.compile(f"{_ALL}{_WHAT}(?:{_WHY}?(?:を|は|が)?{_ALL}(?:自動で|自動的に|だいたい|大体|なるべく)?{_SAME}|の?(?:差|ばらつき|バラつき|バラツキ)を(?:なくし|無くし|減らし))"
                  "(?:て|たい|といて|てほしい|て欲しい)(?:(?:くだ|下)さい|お願い(?:します)?|です)?[。!]*")


def asks(text):
    """「音の大きさをそろえて」のような、クリップの音量をそろえるだけの頼みか。"""
    return len(text) <= 60 and bool(_ASK.fullmatch(re.sub(r"[\s、,]", "", unicodedata.normalize("NFKC", text))))


def _measured(clip, stopped):
    """音のある所の強さの合計、その数、いちばん大きい波。話の間の静かな所は、小さく測られないように外す。"""
    seconds, peak = (clip.end-clip.start)/1000, [0]
    found = levels(clip.path, clip.start/1000, seconds, stopped, peak)
    heard = [value for low, high in voiced(found, seconds) for value in found[int(low*RATE/STEP):int(high*RATE/STEP)+1]]
    return sum(value*value for value in heard), len(heard), peak[0]


def even(movie, stopped=lambda: False, stage=lambda text: None):
    """音量をそろえた動画と、返事を返す。"""
    found = {}
    for at, clip in enumerate(movie.clips):
        if clip.audio and clip.volume:
            stage(f"音の大きさを測っています（{at+1}/{len(movie.clips)}）")
            if (sound := _measured(clip, stopped))[1]:
                found[at] = sound
    if len(found) < 2:
        raise ValueError("音量をそろえるには、音の入ったクリップが 2 つ以上要ります。"+_NOTHING)
    sizes = {}
    for at, (power, count, _) in found.items():
        if count*STEP/RATE < ENOUGH:
            same = [sound for other, sound in found.items() if movie.clips[other].path == movie.clips[at].path]
            power, count = sum(sound[0] for sound in same), sum(sound[1] for sound in same)
        sizes[at] = (power/count)**.5
    now = sorted(size*movie.clips[at].volume/100 for at, size in sizes.items())
    middle = now[len(now)//2] if len(now) % 2 else (now[len(now)//2-1]*now[len(now)//2])**.5
    # 音を割らずに上げられる所まで。小さいクリップが届くように、全体を少し下げることもある
    most = {at: min(LOUDEST, FULL*100/found[at][2]) for at in found}
    goal = max(middle/LOWEST, min(middle, *(sizes[at]*most[at]/100 for at in found)))
    clips, short = list(movie.clips), []
    for at, size in sizes.items():
        wanted = goal*100/size
        if wanted > most[at]*NEAR:
            short.append(at+1)
        if not 1/NEAR < wanted/clips[at].volume < NEAR:
            # もとから割れそうなほど大きい素材でも、今の音量より下げて遠ざけない
            clips[at] = replace(clips[at], volume=max(1, round(min(wanted, max(most[at], min(clips[at].volume, wanted))))))
    changed = [f"{at+1}番 {new.volume}%" for at, (old, new) in enumerate(zip(movie.clips, clips)) if old != new]
    left = f"{'、'.join(map(str, short[:5]))}{'番など' if len(short) > 5 else '番'}は、元の音が小さいので、そろえきれません。" if short else ""
    if not changed:
        raise ValueError((left or "音の大きさは、もうそろっています。")+_NOTHING)
    return replace(movie, clips=tuple(clips)), (f"音量をそろえました（{'、'.join(changed[:5])}{f'、ほか {len(changed)-5} 本' if len(changed) > 5 else ''}）。"
                                                f"{left}戻すときは「元に戻す」を押してください。")
