"""話していない所（音がほとんど無い所）を探して、切り取る。

録音の大きさは機材で違うので、決まった音量では分けない。その素材の、大きい所と静かな所から境目を決める。
"""
from __future__ import annotations

import re
import subprocess
import unicodedata
from array import array
from dataclasses import replace

from .pipeline import ffmpeg_start

RATE = 8000
STEP = 400  # 0.05 秒ごとに、音の大きさを見る
SHORTEST = .6  # この秒数より短い間は、話の息つぎとして残す
PADDING = .15  # 話の始めと終わりが欠けないように、前後に残す秒
MOST = 200  # クリップの数の上限。これより多いと、画面の並びが重くなる。越えるときは、長い間から切る
_HUSHED = 30  # いちばん大きい所がこれより小さい（約 -60 dB）素材は、音が入っていないのと同じ
_NOTHING = "何も変更していません。"

_PLACE = "(?:の?(?:ところ|所|部分|箇所|場所|区間|時間|間))"
_QUIET = (f"(?:無音{_PLACE}?|(?:音|声|音声)(?:が|の)(?:し(?:て(?:い)?)?ない|(?:入って|出て)(?:い)?ない|無い|ない){_PLACE}"
          f"|(?:何も)?(?:しゃべ|喋|話)(?:って|して)(?:い)?ない{_PLACE}|(?:しゃべ|喋|話)(?:ら|さ)ない{_PLACE}|静かな{_PLACE})")
_ASK = re.compile(f"(?:(?:動画|映像|全部|全体)の)?{_QUIET}(?:を|は|だけ)?(?:全部|すべて|自動で|自動的に)?"
                  "(?:切り取|切り落と|カット|切|消|削除|削|取り除|除|除去|詰め|飛ば|スキップ|なく|無く)(?:っ|し|い|り|ってしまっ)?"
                  "(?:て|たい|といて)?(?:(?:くだ|下)さい|ほしい|欲しい|お願い(?:します)?|です)?[。!]*")
MIXED = re.compile(f"{_QUIET}(?:を|は|も|だけ)?[^、。]{{0,6}}(?:切|カット|消|削|除|詰め|飛ば|なく|無く)")


def asks(text):
    """「無音のところを消して」のような、音の無い所を切り取るだけの頼みか。"""
    return len(text) <= 60 and bool(_ASK.fullmatch(re.sub(r"[\s、,]", "", unicodedata.normalize("NFKC", text))))


def levels(path, start, seconds, stopped=lambda: False, peak=None):
    """音の大きさを 0.05 秒ごとに返す。長い素材でもメモリーを使わないように、流しながら読む。

    peak に 1 つ入りの並びを渡すと、いちばん大きい波を入れて返す。"""
    process = ffmpeg_start(["-v", "error", "-nostdin", "-ss", f"{start:.3f}", "-t", f"{seconds:.3f}", "-i", str(path), "-map", "0:a:0", "-vn",
                            "-af", f"aresample={RATE}:first_pts=0", "-ac", "1", "-f", "s16le", "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    found = []
    try:
        while data := process.stdout.read(STEP*2):
            if stopped():
                raise RuntimeError("中止しました。")
            part = array("h", data[:len(data)//2*2])
            if part:
                found.append((sum(value*value for value in part)/len(part))**.5)
                if peak:
                    peak[0] = max(peak[0], max(part), -min(part))
    finally:
        if stopped():
            process.kill()
        process.stdout.close()
        if process.wait() and not stopped():
            raise RuntimeError("音を読めませんでした。"+_NOTHING)
    return found


def voiced(found, seconds, shortest=SHORTEST):
    """音のある範囲（秒）の並び。切る所が無ければ全体、音がほとんど無ければ空。"""
    if not found:
        return []
    order = sorted(found)
    floor, loud = order[len(order)//10], order[min(len(order)-1, len(order)*95//100)]
    if loud < _HUSHED:
        loud = order[-1]
        if loud < _HUSHED:
            return []
    # 26 dB 下か、静かな所の 6 dB 上。ずっと鳴っている音楽は、差が 12 dB より小さいので切らない
    edge = min(max(loud/20, floor*2), loud/4)
    spans = []
    for at, value in enumerate(found):
        if value > edge:
            low, high = max(0, at*STEP/RATE-PADDING), min(seconds, (at+1)*STEP/RATE+PADDING)
            if spans and low-spans[-1][1] < shortest-2*PADDING:
                spans[-1][1] = high
            else:
                spans.append([low, high])
    if spans and spans[0][0] < shortest-PADDING:
        spans[0][0] = 0
    if spans and seconds-spans[-1][1] < shortest-PADDING:
        spans[-1][1] = seconds
    return spans


def _cut(clip, spans):
    """clip のうち、spans（切り出した区間の頭からの秒）だけを残した並び。"""
    parts = []
    for at, (low, high) in enumerate(spans):
        first, last = at == 0, at == len(spans)-1
        start, end = clip.start+round(low*1000), min(clip.end, clip.start+round(high*1000))
        fades = [side for side, here in (("in", first), ("out", last)) if here and clip.fade and clip.fade_side in ("", side)]
        parts.append(replace(clip, start=start, end=end, halves="", join=clip.join if first else "カット", fade=bool(fades),
                             fade_side="" if len(fades) == 2 else "".join(fades), fade_through=clip.fade_through and first))
    return parts


def tighten(movie, stopped=lambda: False, stage=lambda text: None):
    """音の無い所を切り取った動画と、返事を返す。"""
    before = sum(clip.duration for clip in movie.clips)
    sounds = {}
    for at, clip in enumerate(movie.clips):
        if clip.audio and clip.volume:
            stage(f"音の無い所を探しています（{at+1}/{len(movie.clips)}）")
            seconds = (clip.end-clip.start)/1000
            sounds[at] = levels(clip.path, clip.start/1000, seconds, stopped), seconds
    if not sounds:
        raise ValueError("音の入ったクリップがありません。"+_NOTHING)
    kept = {at: voiced(*sound) for at, sound in sounds.items()}
    if not any(kept.values()):
        raise ValueError("音がほとんど入っていないので、残す所が決まりません。"+_NOTHING)
    gaps = sorted(((b[0]-a[1], -at, -i) for at, spans in kept.items() for i, (a, b) in enumerate(zip(spans, spans[1:]))), reverse=True)
    left = {(-at, -i) for _, at, i in gaps[max(0, MOST-len(movie.clips)):]}
    clips, holes = [], 0
    for at, clip in enumerate(movie.clips):
        spans = []
        for i, (low, high) in enumerate(kept.get(at, ())):
            if spans and (at, i-1) in left:
                spans[-1][1] = high
            else:
                spans.append([low, high])
        if not spans or spans == [[0, sounds[at][1]]]:
            clips.append(clip)
            continue
        holes += len(spans)-1+(spans[0][0] > 0)+(spans[-1][1] < sounds[at][1])
        clips += _cut(clip, spans)
    if not holes:
        raise ValueError(f"{SHORTEST:g} 秒より長い、音の無い所はありませんでした。{_NOTHING}")
    after = sum(clip.duration for clip in clips)
    return replace(movie, clips=tuple(clips)), (f"音の無い所を {holes} か所切り取り、{before:.1f} 秒から {after:.1f} 秒にしました。{f'短い {len(left)} か所は、クリップが増えすぎるので残しました。' if left else str()}"
                                                "戻すときは「元に戻す」を押してください。")
