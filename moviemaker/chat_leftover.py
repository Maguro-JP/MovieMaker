"""1 つの文に、できる頼みとできない頼みが並ぶとき（明るくして書き出して）、できなかった分を見つける。

動画は変えない。編集の画面の返事に、できた分と並べて書くためだけに使う。
"""
import re
import unicodedata
from .cutting import Clip, Movie
from .chat_commands import (_ASK_STEM, _CUT_CLIP, _ASK_TAIL, _CUTS_RANGE, _EDGE, _HALF, _RANGE, _QUOTED, _ROW, _STORY_END, _SWAPPED, _OTHER_HALF, _digit_edges, _ordinals, _plain_seconds, _same_words,
                            _words, _MOVE_WORD, edit_clip, edit_music, plain_words, spread)

# 読み比べに使うだけのクリップと動画。どの値も、上げ下げの両方ができる所に置く。
_PROBE = Clip("",100000,100000,True)
_PROBE_MOVIE = Movie((_PROBE,),music="-",level=50)
_ASKS = "(?:し(?:て|たい|といて|ましょう)|する(?!前|とき|時|ため|の|と)|お願い|頼|$)"
# 編集の画面のチャットで、ほかの頼みと一緒には始められない操作。そのまま送れば始まる言い方を添える。
_ALONE = (
    (re.compile("書き出(?:し(?:て|たい|といて|ましょう|を(?:し|お願い|開始)|お願い|も(?:し|お願い)|$)|す$|そう$)"),"書き出しは、「書き出して」とだけ送ると始まります。"),
    (re.compile("(?:エクスポート|保存)(?:を|も)?"+_ASKS),"動画のファイルにするときは、「書き出して」とだけ送ってください。"),
    (re.compile("^(?:(?:それを|これを|動画を|最後に|それから|あとで?|次に|すぐ)*)(?:試写|プレビュー|再生)(?:を|も)?"+_ASKS),"試写は、「試写」とだけ送ると始まります。"),
    (re.compile("(?:複製|コピー|貼り付け)(?:を|も)?"+_ASKS),"複製は、「複製」とだけ送ってください。"),
    (re.compile("[0-9]秒(?:間)?に(?:縮め|ちぢめ)て"),"長さを縮めるときは、「3秒に縮めて」のように、それだけを送ってください。"),
    (re.compile("続きを?(?:生成|作)|間を生成|つなぎを?(?:生成|作)"),"続きやつなぎは、それだけを送ってください。"),
)
# 字幕の頼みのうち、チャットでは変えられない物。ほかの字幕の頼みと同じ句に書かれていても、読み飛ばさない。
_CAPTION = "(?:字幕|テロップ|文字)[^、。]{0,8}?"
_CAPTION_ONLY = "字幕でチャットから変えられるのは、文、位置（上・中央・下）、色（白・黄・水色・桃）、大きさです。大きさは、「字幕を大きくして」「字幕の大きさを60にして」だけを送るか、編集画面の右にある「字幕」の「サイズ」で変えられます。"
_CAPTION_UNREAD = re.compile(_CAPTION+"(大き[くめい]|小さ[くめい]|太[くめ]|細[くめ]|フォント|サイズ|書体|(?:赤|青|緑|黒|紫|灰|銀|金|茶|橙|オレンジ|グレー)(?:色|字)?[くにで]|右|左)")
# 済んだ頼みの続きにすぎない語（それを、もう少し）。これだけの句は、できなかった頼みとして数えない。
_POINTS = re.compile("(?:そこ|ここ|それ|これ|あれ|全部|全体|すべて|画面|動画|映像|この|その|今の|クリップ|から|まで|[をはもにのがで]|まず|次に|最後に|それから|あと|そして|もっと|もう少し|少し|ちょっと)*")
_WISH = re.compile("いい感じ|良い感じ|感じに|雰囲気|見やすく|聞きやすく|きれい|綺麗|自然に|ちゃんと|うまく|上手|適当|ように")
# 編集の動詞の一覧に無い、頼みの動詞
_MORE_VERBS = "(?:隠し|回し|載せ|のせ|並べ|貼っ|揃え|そろえ|寄せ|ずらし|縮め|広げ|抜い|塗っ|重ね|除い|鳴らし|送っ|直し|残し|分け|割っ|書い)"
# 相手を書かなくても、何の頼みかが分かる動き。編集の画面のチャットには、どれも無い。
_OWN_ACTION = "追加|移動|回転|拡大|縮小|ズーム|合成|挿入|逆再生|クロップ|トリミング|切り抜き|分割|手[ブぶ]れ補正|ループ|リバース"
_ACTION = "(?P<action>"+_OWN_ACTION+"|消去|[ァ-ヶー]{2,8}|[一-鿿]{2}|[一-鿿][ぁ-ゟ]{0,3}く(?=し)|つなげ(?=て)|伸ばし(?=て)|動かし(?=て))?"
_REQUEST = re.compile("(?:"+_ACTION+"(?:"+_ASK_STEM+")?|"+_MORE_VERBS+")(?:て|たい|といて)$|(?:カット|削除|分割|消去|移動|追加|変更|非表示|回転|拡大|縮小|反転|ズーム|ぼかし)$|(?:なし|オフ|オン)に?$")
# 「N倍」の数が無い倍速と、巻き戻し。編集の言葉だけでできているので、下の見分け方では拾えない。
_BARE_PACE = re.compile("(?<![0-9.])倍速(?:に(?:し|変え)て)?$|巻き戻して$")
# 残す頼み（字幕は残して）は、ほかの頼みが触らなければ守れている。「だけ残して」は、ほかを切る頼みなので当てない。
_KEPT_AS_IS = re.compile("(?<!だけ)(?<!だけを)残し(?:て|たい|といて)$")
# 秒を書いた切り取り（3秒以降をカットして）
_CUT_SECONDS = re.compile("[0-9]秒(?:目|間)?(?:以降|以後|以前|より(?:前|後|あと)|から|まで).{0,6}(?:カット|削除|消去|分割)")
# 前の句の字幕を受けて、大きさを頼む句（字幕を黄色にして、大きくして）
_CAPTION_SIZE = re.compile("(?:もっと|もう少し|もうちょっと|少し|ちょっと|さらに|文字を?)?(?:大き|小さ|太)(?:く|めに)(?:し|変え)?(?:て|たい|といて)?$")
# 前の句の字幕を受けて、場所や色を頼む句（字幕を黄色にして、上にして）。離れた所に書くと、掛かっていないことがある。
_CAPTION_LOOK = re.compile("(?:(?:位置|場所|色)[をは])?(?:(上|下|中央)|(白|黄|水色|桃)色?)(?:に|で)(?:し|変え|置い|移動し)?(?:て|たい|といて)?$")
_CAPTION_APART = "字幕の色と位置は、「字幕を上に」のように 1 つずつ送ってください。"
_NAMES = re.compile("明るさ|彩度|コントラスト|音量|(?<![一-鿿])音声?(?!楽)|声|BGM|音楽|字幕|テロップ|速度|スピード|速さ|フェード|ノイズ|効果|番|クリップ|カット|分割|真ん中|途中|シーン|場面",re.I)
# 「…して」のあとで、別の頼みに変わる所。「してください」「していて」「してもらえる」「してから」のような続きでは切らない。
_NEXT = re.compile("(?<=[しけげめえべせきいっれち]て)(?:から|そして|あと)?(?!(?:から|くだ|下さ|ほし|欲し|おい|おく|おき|み(?:て|る|た)|い(?:る|た|く|て|ま|な)|く(?:れ|だ)|もら|いただ|頂|ちょうだい|頂戴|しま|あげて|ある|あり"
                   r"|も(?:いい|良い|ら)|は|ね|よ|な|の|た|る|ま|$|[、。,!]))|(?<=ください)|(?<=下さい)|(?<=お願いします)")


def _clauses(command):
    """文を、頼み 1 つずつの句に分ける。字幕の文の中では切らない。"""
    held = []
    def hold(m):
        held.append(m.group())
        return f"\ue000{len(held)-1}\ue001"
    marked = _QUOTED.sub(hold,command)
    for part in re.split("[、。,!?]",marked):
        # 理由の句（音が小さいので）は、頼みではない。
        for told in list(_STORY_END.finditer(part))[-1:]:
            part = part[told.end():]
        for clause in _NEXT.split(part):
            if clause:
                yield re.sub("\ue000(\\d+)\ue001",lambda m:held[int(m[1])],clause)


def _read(clause):
    """句だけを送ったときに、頼みとして読めるか。"""
    try:
        clause = spread(plain_words(clause))
        if _CUT_CLIP.fullmatch(clause):
            return True
        if _RANGE_ASK.search(_digit_edges(_same_words(_ordinals(_QUOTED.sub("",clause))))):
            return True
        if edit_music(_PROBE_MOVIE,clause):
            return True
        edit_clip(_PROBE,clause)
    except ValueError as exc:
        return not str(exc).startswith("変更できませんでした")
    return True


_RANGE_ASK = re.compile(_RANGE+"|"+_EDGE.pattern+"|"+_HALF.pattern)


def _unread(clause, quoted=False):
    """掛けられなかった頼みの句なら、(伝える語, 添える案内) を返す。頼みでないか、読めた句は None。"""
    words = f"「{clause if len(clause) <= 40 else clause[:40]+'…'}」"
    plain = _QUOTED.sub("「」",clause)
    asked = plain[:len(plain)-_ASK_TAIL.match(plain[::-1]).end()]
    for pattern,advice in _ALONE:
        if pattern.search(asked) or pattern.search(plain):
            return words,advice
    if m := _CAPTION_UNREAD.search(plain):
        # 「字幕を右上に」は、上だけが掛かっている。
        return words+(f"のうち「{m[1]}」" if _read(clause) else ""),_CAPTION_ONLY
    if quoted and "「" not in plain and re.search("字幕|テロップ|文字|タイトル",plain):
        return None  # 「字幕を入れて「こんにちは」」は、句が分かれていても、1 つの頼みとして読めている
    if not _REQUEST.search(asked) or _KEPT_AS_IS.search(asked) or _WISH.search(asked) or _read(clause):
        return None
    # 相手を書かない句（もう少し下げて）は、前の句の続きとして読んだ頼みかもしれない。
    verb = _REQUEST.search(asked)
    about = asked[:verb.start()]
    action = verb["action"] or ""
    if re.fullmatch(_OWN_ACTION,action) and _POINTS.fullmatch(re.sub("[0-9]+度(?:に|だけ)?|[右左]に","",about)) or _CUT_SECONDS.search(asked) or _BARE_PACE.search(asked):
        return words,""
    if not re.search("(?:を|は|も|に|の|が|だけ|で)$|「」",about):
        return None
    if re.fullmatch("|明るく|暗く|(?:"+_MOVE_WORD+")|カット|削除|消去|変更|分割",action):
        # 相手が「そこを」「全体を」だけの句は、前の句の続きとして読んだ頼みかもしれない。
        _,known = _words(about)
        return (words,"") if not _POINTS.fullmatch(about) and (known.count(0) or _NAMES.search(about)) else None
    return words,""


def leftover_requests(command):
    """command の中で、編集の画面のチャットが掛けられなかった頼みを、(伝える語, 案内) の並びで返す。"""
    if len(command) > 2000 or "\ue000" in command:
        return []  # これより長い文は、句ごとに読み直すと返事が遅れる。\ue000 は、字幕の文の置き場所の印に使う
    clauses = list(_clauses(unicodedata.normalize("NFKC",command)))
    left = []
    quoted = bool(_QUOTED.search(command))
    whole = _QUOTED.sub("",_SWAPPED.sub("",command))  # 名指しした字幕の文は、場所や色を探す前に外して読まれる
    # 書いた区間を切り取ったときは、その句だけが掛かっている。
    cut = next((i for i,clause in enumerate(clauses) if _CUTS_RANGE.search(_plain_seconds(_QUOTED.sub("",clause)))),None)
    caption = False  # 前の句が、字幕だけへの頼みか
    for i,clause in enumerate(clauses):
        found = _unread(clause if i else _OTHER_HALF.sub("後半",clause),quoted)  # 文の頭の「残り」は、分けた組のもう片方
        plain = _QUOTED.sub("「」",clause)
        asked = plain[:len(plain)-_ASK_TAIL.match(plain[::-1]).end()] if caption and found is None else ""
        look = _CAPTION_LOOK.fullmatch(asked)
        if _CAPTION_SIZE.fullmatch(asked):
            found = f"「{clause}」",_CAPTION_ONLY
        elif look and not re.search("字幕[^、。]{0,5}"+(look[1] or look[2]),whole):
            found = f"「{clause}」",_CAPTION_APART
        else:
            caption = bool(re.search("字幕|テロップ",plain)) and not re.search("明るさ|彩度|コントラスト|音|声|BGM|画面|映像",plain,re.I)
        if found is None and cut is not None and i != cut and _read(clause):
            found = f"「{clause}」","区間のカットと、ほかの頼みは、1 つずつ送ってください。"
        if found and found not in left:
            left.append(found)
    return left


def leftover_note(command):
    """できなかった分を伝える文。無ければ空の文。"""
    left = leftover_requests(command)
    if not left:
        return ""
    words = "".join(words for words,_ in left[:5])+(f"ほか {len(left)-5} 件" if len(left) > 5 else "")
    return f"\nできなかった分: {words}。この分は何もしていません。"+"".join(dict.fromkeys(advice for _,advice in left))
