"""Typed, reversible changes. No model-generated code or shell commands."""
from dataclasses import replace
import re
import unicodedata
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


# 編集か生成かは、「編集の言葉を全部取り除いたら、何も残らないか」で決める。情景の名詞や動詞
# （森、猫、歩く）は残るので、「明るく」や「カット」が入った情景の文は、新しい動画の生成になる。
# 編集の指示が生成に回ったときは、足りない語を下の一覧に 1 語足す。

# 編集の指示の核になる語。1 つも無い文は編集にしない（助詞や数字だけでできた文を、編集にしないため）。
_EDIT_CORE = (
    "明るく","明るさ","明るめ","明るすぎ","暗く","暗め","暗すぎ","彩度","コントラスト","音量","字幕",
    "カット","削除","切り取り","切り取って","切り取る","切って","切る","削って","削る","分割","補正","ノイズ",
    "モノクロ","セピア","鮮やか","ぼかし","反転","シャープ","効果","エフェクト","クロスフェード","フェード",
    "無音","ミュート","速度","スピード","倍速","倍","書き出し","書き出して","書き出す","続き","つなぎ","間を生成",
)
# 何を・どこを変えるか
_EDIT_TARGET = (
    "全体","全部","すべて","全て","全クリップ","動画","映像","画面","クリップ","素材","背景","顔","BGM","音声","音","声",
    "番目","番","本目","カット目","冒頭","先頭","最初","始め","はじめ","頭","末尾","最後","終わり","後ろ","お尻","ラスト",
    "前後","真ん中","前","今","さっき","この","ここ","これ","それ","あれ","へん","あたり","ところ","所","地点","部分","間",
    "以外","ファイル","MP4","mp4",
)
# 値の単位と、字幕の位置・色（数字と記号は、_EDIT_WORD が 1 文字ずつ取り除く）
_EDIT_VALUE = (
    "秒","秒間","パーセント","半分","最大","最小","ゼロ","元","上","下","中央","白","白く","黄","黄色","黄色く","水色",
    "桃","桃色","ピンク","色","色味","位置","文字","左右","イン","アウト","オン","オフ","アップ","ダウン","なし","無し","あり",
)
# 程度
_EDIT_DEGREE = (
    "もっと","もう","あと","まだ","少し","すこし","ちょっと","ちょい","ほんの","ごく","わずか","若干","気持ち","かなり","やや",
    "さらに","とても","とっても","すごく","めっちゃ","超","ぐっと","一気","だいぶ","全体的","やっぱり","やはり","すぎ","しすぎ",
    "だけ","まで","ずつ","強く","弱く","高く","低く","大きく","小さく","強め","弱め","高め","低め","大きめ","小さめ","速く","遅く",
    "調","っぽく",
)
# 動詞と文末。「暗くなる」「暗くなって」は絵の中の変化の説明にも使うので、頼む形（なるように、ならない?）だけを入れる
_EDIT_VERB = (
    "する","して","した","したい","します","しました","しましょう","しよう","しない","したら","すれば","しといて","させ",
    "上げ","下げ","あげ","さげ","入れ","付け","つけ","かけ","消し","消す","消さ","外し","外す","変え","変えず","戻し","戻す",
    "やめ","落とし","抑え","絞って","絞る","動かし","なくし","取って","取り除い","減らし","足し","伸ばし","見せ","教え",
    "移動","変更","追加","表示","非表示","再生","生成","作成","作って","作る","つくって","つくる","保存","やり直し",
    "リセット","解除","軽減","除去","つなぐ","つないで","つなげ","でき","られ",
    "なるよう","ならない","なります","なりません","なりすぎ","なってほしい","なって欲しい",
    "おいて","みて","やる","お願い","ください","下さい","ほしい","欲しい","くれ","もらえ","いらない","不要",
    "です","ですか","ます","ますか","ました","ません","ない","ないで","たい","よう","んです","んですが","んだけど","のですが","けど",
    "って","そのまま","どう","何","何も","いい","仕方","て","た","る",
)
# 助詞、理由のつなぎ、今の見え方・聞こえ方を言う語
_EDIT_PARTICLE = (
    "を","に","の","は","が","も","と","で","へ","から","ので","という",
    "明るい","暗い","大きい","小さい","大きすぎ","小さすぎ","多い","少ない","気になる","見える","見えない","見えなく","見えません",
    "見づらい","見づらく","見にくい","見にくく","見やすい","見やすく","見たい","読めない","よく",
)
# 長い語から先に試す（「カット目」を「カット」と「目」に分けない）。文末に付く「ね・よ・か・な・ー」などは、
# 句の終わりにあるときだけ取り除く（文の途中の「かに」「なか」を、助詞の並びとして消さない）。
_EDIT_WORD = re.compile("|".join(map(re.escape,sorted(
    _EDIT_CORE+_EDIT_TARGET+_EDIT_VALUE+_EDIT_DEGREE+_EDIT_VERB+_EDIT_PARTICLE,key=len,reverse=True)))
    + r"|[\W_]|\dつ?|[ねよかなわーw](?=[ねよかなわーw]*(?:\W|$))")
# 対象の名詞で終わる句（「分割した画面」「モノクロの映像」）は、絵の説明であって、指示ではない。
_EDIT_SUBJECT = ("動画","映像","画面","背景","顔","クリップ","素材")
# 字幕の文。中に「を許さないので、閉じていない「が何万個あっても、文字数に比例する時間で終わる。
_CAPTION = re.compile('「[^「」]*」|"[^"]*"')
# These open the inbetween generator, which reads the rest of the text as its prompt.
_JOIN = re.compile(r"続き(?=$|[\s\d、。:]|を(?:生成|作|\d))|(?:(?:前|今|さっき|この)の?)?動画の続きを(?:生成|作)|"
                   r"間を生成|つなぎ(?=$|[\s\d、。:]|を(?:生成|作|\d))")


def is_edit_request(text):
    """Whether the text clearly asks to edit the last video, not to generate a new one."""
    text = unicodedata.normalize("NFKC",text).strip()
    t = re.sub(r"\s+","",text)
    if t in ("試写","再生","編集","動画編集") or _JOIN.match(text):
        return True
    # 字幕の文は自由な文なので、判定に使わない。
    t = _CAPTION.sub("",t)
    # 編集の指示は短い。長い文は情景の説明として扱い、長い入力で画面を止めない。
    if len(t) > 120:
        return False
    words = _EDIT_WORD.findall(t)
    if sum(map(len,words)) < len(t) or not set(_EDIT_CORE).intersection(words):
        return False
    return not any(clause.endswith(_EDIT_SUBJECT) for clause in re.split("[、。,!?]",t))
