"""Typed, reversible changes. No model-generated code or shell commands."""
from dataclasses import replace
import re
from .cutting import EFFECTS


def match(pattern, text):
    m = re.search(pattern, text)
    return m.group(1) if m else None


def bounded(value, low, high, label):
    if not low <= value <= high:
        raise ValueError(f"{label}は {low}〜{high} で指定してください。")
    return value


def acting(plan, text):
    change = {}
    for word, direction in (("左",1), ("右",-1), ("正面",0)):
        if word in text:
            change["direction"] = direction
    if re.search("微笑|笑顔|笑って|にっこり", text):
        change["smile"] = True
    if re.search("まばたき|瞬き|笑顔なし|笑わない", text):
        change["smile"] = False
    if re.search("うなず|頷|会釈", text):
        change["nod"] = not re.search("なし|しない|やめ|かない", text)
    for title, key, lo, hi in (("風","breeze",0,100),("動き","strength",25,140)):
        value = match(title+r"[^、。\d]{0,5}(\d+)",text.replace("秒","秒、"))
        if value and not re.search(title+r"[^、。\d]{0,5}\d+秒",text):
            change[key] = bounded(int(value),lo,hi,title)
        elif title in text:
            if re.search(title+"[^、。]{0,5}(なし|止め|オフ|消し)",text):
                change[key] = lo
            elif m := match(title+"[^、。]{0,5}(弱|強|控えめ|小さ|大き)",text):
                change[key] = min(hi,max(lo,getattr(plan,key)+(15 if m in ("強","大き") else -15)))
    if change.get("breeze"):
        change.update(full=True,hd=False)
    if n := match(r"(\d+)秒",text):
        change["seconds"] = bounded(int(n),3,6,"待機時間")
    if not change:
        raise ValueError("例：視線を右に、風を弱く、動き80%、5秒、微笑んで")
    return replace(plan,**change)


def describe(plan):
    return "・".join([{-1:"右",0:"正面",1:"左"}[plan.direction],
                     "微笑み" if plan.smile else "まばたき",
                     "うなずきあり" if plan.nod else "うなずきなし",
                     f"{plan.seconds}秒",f"風{plan.breeze}%",f"動き{plan.strength}%"])


def edit_clip(c, text):
    changes = {}
    if caption := re.search('「([^」]*)」|"([^"]*)"',text):
        changes["caption"] = caption.group(1) or caption.group(2) or ""
        text = text[:caption.start()]+text[caption.end():]
    elif re.search("字幕を?(消|削除|なし|外)",text):
        changes["caption"] = ""
    if "字幕" in text:
        if pos := match("字幕[^、。]{0,5}(上|下|中央)",text):
            changes["position"] = pos
        if color := match("字幕[^、。]{0,5}(白|黄|水色|桃)",text):
            changes["color"] = color
    if "補正をリセット" in text:
        changes.update(brightness=0,contrast=100,saturation=100,denoise=False)
    for label,key,lo,hi in (("明るさ","brightness",-100,100),("彩度","saturation",0,200),
                            ("コントラスト","contrast",0,200),("音量","volume",0,200)):
        if raw := match(label+r"(?:を|は|:|に|だけ)*([+-]?\d+)",text):
            changes[key] = bounded(int(raw),lo,hi,label)
        elif m := match(label+"(?:を|だけ)*(上げ|下げ|強く|弱く)",text):
            changes[key] = bounded(getattr(c,key)+(10 if m in ("上げ","強く") else -10),lo,hi,label)
    if "明るく" in text or "暗く" in text:
        changes["brightness"] = bounded(c.brightness+(5 if "明るく" in text else -5),-100,100,"明るさ")
    if "ノイズ" in text:
        changes["denoise"] = not re.search("ノイズ(軽減|除去|補正)を?(オフ|解除|なし)",text)
    if "無音" in text or "ミュート" in text:
        changes["volume"] = 100 if "解除" in text else 0
    if "volume" in changes and not c.audio:
        raise ValueError("音声のない素材です。音量の指定を外してください。")
    if speed := match(r"(\d+(?:\.\d+)?)倍",text):
        changes["speed"] = bounded(float(speed),.5,2,"速度")
    for effect in EFFECTS:
        if effect not in ("なし","明るく") and effect in text:
            changes["effect"] = effect
    if re.search("(効果|エフェクト)を?(なし|外|解除)",text):
        changes["effect"] = "なし"
    if "クロスフェード" in text:
        changes["join"] = "クロスフェード"
    elif "フェード" in text:
        changes["fade"] = "なし" not in text
    for label,key,sign in (("冒頭|最初|先頭","start",1),("末尾|最後","end",-1)):
        if n := match(r"(?:"+label+r")(?:の|を)?(\d+(?:\.\d+)?)秒",text):
            changes[key] = getattr(c,key)+sign*round(float(n)*1000)
    revised = replace(c,**changes)
    if revised.end-revised.start < 50:
        raise ValueError("カット後に0.05秒以上残してください。")
    if point := match(r"(\d+(?:\.\d+)?)秒で分割",text):
        return revised.split(revised.start+round(float(point)*1000))
    if not changes:
        raise ValueError("変更できませんでした。例：冒頭1秒カット、少し明るく、字幕「こんにちは」")
    return (revised,)


def edit_movie(movie, row, text):
    ranged = edit_range(movie,row,text)
    if ranged is not None:
        return ranged
    command = re.sub('「[^」]*」|"[^"]*"',"",text)
    if n := match(r"(\d+)(?:番|本目|カット目)",command):
        row = int(n)-1
    if not 0 <= row < len(movie.clips):
        raise ValueError("対象のクリップを選択してください。")
    all_clips = bool(re.search("全部|全体|すべて|全クリップ",command))
    result = []
    for i,clip in enumerate(movie.clips):
        if row == i or all_clips:
            result.extend(edit_clip(clip,text))
        else:
            result.append(clip)
    return replace(movie,clips=tuple(result)),row


def edit_range(movie,row,command):
    """Apply an edit only between two playback times within one clip."""
    clean = re.sub('「[^」]*」|"[^"]*"',"",command)
    m = re.search(r"(\d+(?:\.\d+)?)秒?(?:から|〜|~|～|-)(\d+(?:\.\d+)?)秒",clean)
    if not m:
        return None
    if n := match(r"(\d+)(?:番|本目|カット目)",clean):
        row = int(n)-1
    if not 0 <= row < len(movie.clips):
        raise ValueError("対象のクリップを選択してください。")
    c = movie.clips[row]
    a,b = (c.start+round(float(v)*1000*c.speed) for v in m.groups())
    if not c.start<=a<b<=c.end or b-a<50:
        raise ValueError(f"選択した区間は {c.duration:.3f} 秒です。範囲を確認してください。")
    prefix = suffix = ()
    if a>c.start:
        left,c = c.split(a)
        prefix = (left,)
    if b<c.end:
        c,right = c.split(b)
        suffix = (right,)
    action = command.replace(m.group(), "",1)
    if re.search("カット|削除|切り取",re.sub('「[^」]*」|"[^"]*"',"",action)) and "字幕" not in action:
        middle = ()
        if not prefix and not suffix:
            raise ValueError("クリップ全体を削除する範囲です。")
    else:
        middle = edit_clip(c,action)
    clips = movie.clips[:row]+prefix+middle+suffix+movie.clips[row+1:]
    return replace(movie,clips=clips),min(row+len(prefix),len(clips)-1)
