"""動画編集のチャットの頼みを、語に分けて読む。

クリップの並べ替え・切り取り、画面の縦横、fps、字幕の大きさ、つなぎのように、chat_commands が 1 つの文型では拾えない頼みを受け持つ。
文を、語の種類（どこを、何を、どうする、丁寧な言い方）の並びに直し、語の順番には頼らずに意味を決める。
知らない語が 1 つでも残る文は読まずに None を返す。情景の文（夕日の海を歩く猫）を、編集の頼みとして受けないため。
"""
from dataclasses import dataclass, field, replace
from functools import lru_cache
import re
import unicodedata

from .chat_commands import _ordinals, _plain_seconds, _written_numbers, asks_shrink, edit_clip, edit_music, split_through, PICK_MUSIC
from .cutting import COLORS, GLIDES, SIZES, Clip, Movie
from .edit_length import seconds_of

_LIMIT = 200  # これより長い文は、情景の説明として読む
_NOTHING = "何も変更していません。"
RATES = (24, 25, 30, 60)

_N = r"\d{1,6}(?:\.\d{1,3})?"
_ABOUT = "(?:くらい|ぐらい|ほど|あたり|頃|ごろ)?"
_SEC = "秒(?:目|間)?"+_ABOUT
_PART = "(?:の?(?:間|あいだ|ところ|所|とこ|部分|区間))?"
_CLIP = "(?:クリップ|場面|シーン|カット(?![しすをで、。]|お願い|$))"
_THING = "(?:"+_CLIP+"|動画|映像|やつ|素材)"
_HEAD = "(?:一番|いちばん)?(?:最初|冒頭|先頭|始まり|始め|はじめ|初め|出だし|頭)"
_TAIL = "(?:一番|いちばん)?(?:最後|末尾|終わり|おわり|ラスト|お尻|おしり)"
_TINT = "(?:緑|紫|ピンク|レトロ|シネマ|映画|フィルム)"
_LIKE = "(?:っぽ[いく]|風|みたい[なに]|のよう[なに]|の?(?:感じ|雰囲気)(?=に)|系|調)"
_OLD = "(?:昔|古い|昭和)の?(?:映画|フィルム|映像|ビデオ)"
_NIGHT, _EVENING = "夜|真夜中|月夜|月明かり", "夕方|夕焼け|夕日|夕暮れ|黄昏"
_DISLIKED = re.compile("(?:の|色)?(?:を|が|は)?(?:直|なお|治|抑え|弱|薄|嫌|気に)")
_TONES = ("古い映画", "夜の色", "夕方の色", "暖かい色", "冷たい色")

# (語の種類, 書き方)。上から順に試すので、長く決まった書き方を先に置く。
_TOKENS = [(kind, re.compile(pattern, re.I)) for kind, pattern in (
    ("whole", "(?:全体|端|はし)(?:が|も|まで)(?:入る|映る|見える|切れない)ように|切らずに(?=収め|おさめ)|(?<=ずに)(?:収め|おさめ)"),
    # どこを（時間）
    ("range", rf"({_N})(?:{_SEC})?(?:から|[~〜-])({_N}){_SEC}(?:まで)?{_PART}"),
    ("since", rf"({_N}){_SEC}(?:以降|以後|(?:から|より)(?:後ろ?|あと|先|{_TAIL})(?:まで)?|から){_PART}"),
    ("until", rf"(?:{_HEAD}から)?({_N}){_SEC}(?:以前|まで(?!にし)|より前){_PART}"),
    ("head", rf"{_HEAD}の?({_N}){_SEC}{_PART}"),
    ("tail", rf"(?:{_TAIL}|後ろ)の?({_N}){_SEC}{_PART}"),
    ("half", "(前半|後半)(?:の?(?:部分|半分))?"),
    ("goal", rf"({_N}){_SEC}(?:で(?:終わる|終わらせる|おわる)ように|までに(?=し))"),
    ("point", rf"({_N}){_SEC}(?:の?(?:ところ|地点|時点|位置|とこ))?で"),
    ("goal", rf"({_N}){_SEC}に(?:(?:なる|する|収まる|おさまる)ように)?"),
    # どこを（クリップ）
    ("clip", rf"(\d{{1,4}})(?:番目?|つ目|個目|本目|(?:場面|シーン|カット)目)(?:の{_THING})?|(?:クリップ|場面|シーン)(\d{{1,4}})(?:番目?)?"),
    ("edgeclip", rf"(?:({_HEAD})|({_TAIL})|(?:真ん中|まんなか|中央|中間))の(?:{_CLIP}|動画|映像)"),
    ("all", "(?:動画|映像|作品)?の?(?:全体|全部|ぜんぶ|全て|すべて|全クリップ|全場面|全シーン|どの(?:場面|クリップ|シーン)も)(?:的に)?(?:の(?:クリップ|場面|シーン|動画))?"),
    # この画面ではできないこと。頼みの全部がこれだけのとき、理由と代わりの言い方を返す
    ("cannot:reverse", "逆再生|(?:巻き?戻し|まきもどし)(?:みたいに|のように|風に)?|逆(?:から|回し)(?:に|で)?(?:再生)?"),
    ("turn", rf"(?:上下(?:が|を|に|は)?(?:反転|逆(?:さま|さ|向き)?|さかさま|ひっくり返)|逆さま|さかさま)(?:(?:だから|なので|なんで)(?=直)|に?(?:なって(?:い)?る|映って(?:い)?る)(?:から|ので|のを?)?(?=直))?|(?:{_N}度)?(?:右|左|時計回り|反時計回り)?(?:に|へ)?(?:{_N}度)?(?:回転|回し|回(?=して)|傾け)|{_N}度"),
    ("glide", "(?:ゆっくりと?|だんだん|徐々に|じわじわと?|少しずつ)(拡大|縮小|ズームアウト|ズーム(?:イン|アップ)?)(?:する(?:動き|の)(?=を|は)|していく動き|の動き)?|カメラの(?:動き|ズーム)(?=を?(?:やめ|止め|なし|無し|外し|消し|なくし|無くし))"),
    ("fill", "(?:画面)?いっぱい(?:に|(?=を?(?:やめ|止め)))|画面全体に(?=し)|(?:余白|黒い?(?:帯|余白|縁|枠|ふち))(?:を|は|が)?(?:付けずに|つけずに|(?:出|入ら|付か|つか)ないように|なし(?:に|で))"),
    ("margin", "余白|(?:(?:上下|左右|両側|両端|周り|まわり)の)?黒い?(?:帯|余白|縁|枠|ふち)"),
    ("zoom", rf"(?:真ん中|まんなか|中央|中心)?(?:を|に)?(?:({_N})(倍|%|パーセント)に?)?(拡大|縮小|ズームアウト|ズーム(?:イン|アップ)?|アップ(?=に))"),
    ("cannot:crop", "切り抜[いき]|くり抜[いき]|トリミング|クロップ"),
    # 何を、どんな値に
    ("effect", "(モノクロ|白黒|セピア|ぼかし?|シャープ)(?:色|映画|写真|画像)?(?:みたいに|のように|っぽく|っぽい感じ|風|調)?"),
    ("tone", rf"({_OLD})(?:みたい[なに]|のように|っぽ[いく]|風)|({_NIGHT})(?:の色|色)?{_LIKE}|({_EVENING})(?:の色|色)?{_LIKE}"
             rf"|((?:赤|黄色?|オレンジ|茶)色?{_LIKE}|(?:赤|黄色?)み|(?:暖|温|あたた)か(?:い|く|み|そう[なに])|暖色系?)|((?:青|水色|ブルー)色?{_LIKE}|青み|冷た[いく]|(?:寒|冷た|涼し)(?:そう[なに]|く|い)|寒色系?)"),
    ("cannot:tint", rf"(?:緑)み|{_TINT}色?{_LIKE}|色温度|ホワイトバランス"),
    ("mirror", "左右(?:を|に|が)?(?:反転|逆|入れ替え)|鏡(?:みたいに|のように|写しに?)?(?:反転)?"),
    ("purpose", "(スマホ|携帯|TikTok|ティックトック|リール|ショート(?:動画)?|(?:インスタの)?ストーリーズ?|YouTube|ユーチューブ|インスタ|パソコン|テレビ)(?:用に?|向けに?|で(?:見る用に?|見やすい(?:ように)?))"),
    ("size", r"(縦(?:長|型|向き|画面)?|9:16)|(横(?:長|型|向き|画面)?|16:9)|(正方形|真四角|ましかく|スクエア|1:1)|(フルHD|フルハイビジョン|1080p|FHD)|(HD|720p)|(4K|2160p|1440p)|(\d{3,4})[x×*](\d{3,4})"),
    ("fps", rf"(?:フレームレート|fps|コマ数)(?:を|は|:)?({_N})(?:fps)?|({_N})fps"),
    ("speed", rf"({_N})?倍速(?:再生)?|({_N})?倍の(?:再生)?(?:速さ|速度|スピード|テンポ)|(半分)の(?:再生)?(?:速さ|速度|スピード)"),
    ("times", rf"({_N})倍"),
    ("level", rf"({_N})(?:%|パーセント)|(半分)"),
    ("both", "(?:フェードイン(?:と|、|・|/|&|も)*フェードアウト|フェードイン・?アウト|フェードアウト(?:と|、|・|も)*フェードイン)(?:の?両方)?"),
    ("fadeout", "(?:だんだん|徐々に|ゆっくり)?(?:暗く|黒く)(?:なっ|し)て終わ(?:(?:る|らせる)ように(?=し)|らせ(?=て)|っ(?=て))"),
    ("fadein", "フェードイン"), ("fadeout", "フェードアウト"),
    ("cross", "クロスフェード|ディゾルブ|オーバーラップ"), ("fade", "フェード"),
    ("joint", "(?:クリップ|場面|シーン)?(?:同士|どうし)?の?(?:つなぎ目?|つなぎめ|繋ぎ目?|切り替わり|切り替え|切替|変わり目|トランジション|境目)|(?:クリップ|場面|シーン)(?:同士|どうし|の間)"),
    ("soft", "ふわっと|なめらかに|滑らかに|スムーズに"),
    ("connect", "(?:つな|繋)(?:い(?=で)|げ)"),
    ("order", "(?:場面|クリップ|シーン|再生)?の?(?:順番|順序|並び順|並び|順)"),
    ("sort", "並べ替え|並び替え|並べ直し|並べ"), ("reverse", "逆|反対"),
    ("swap", "入れ替え|入れかえ|いれかえ|交換"),
    ("dup", "複製|コピー|(?:もう(?:一度|一回|1回|1度))?(?:繰り返し|くり返し|くりかえし|リピート)"),
    ("split", "分割|分け|割っ|区切っ"), ("two", "[2二]つに"),
    ("bgm", "BGM|音楽|曲"),
    ("steady", "(?:手(?:ブレ|ぶれ|振れ|ブれ|振れ)|(?:画面|映像|カメラ|動画)の?(?:揺れ|ゆれ|ブレ|ぶれ))(?:が(?:ひど|酷|気にな|目立)[^、。]{0,3}(?:ので|から|んで)、?)?(?:[をがの]?(補正|軽減|修正)(?:を(?=し|付け|つけ|入れ|かけ|掛け))?|[をが]?直(?=し|す))?"),
    ("hush", "(?:(?:音声?|声|マイク|録音)の?(?:ノイズ|雑音)|雑音|ノイズ音|ホワイトノイズ|(?:ザー+|サー+|ジー+|シャー+)[ッっ]?(?:と(?:いう|いった)|って(?:いう)?)?(?:音|ノイズ|雑音))(?:[のを]?(軽減|除去))?"), ("sound", "音声|音量|音|ボリューム|サウンド|(?:人の|話し)?声(?=(?:[をはが]|の音量を?)(?:もっと|もう少し|少し|ちょっと)?(?:大き|小さ|聞))"),
    ("caption", "(?:字幕|テロップ|文字|キャプション|テキスト|字)(?:の(?:文字?|内容|中身|言葉|文章|文面|フォント|字)(?!サイズ))?"),
    ("pace", "再生速度|速度|スピード|速さ|テンポ|動き"),
    ("item", "明るさ|彩度|コントラスト"),
    ("fontsize", "大きさ|サイズ"), ("place", "位置|場所"), ("length", "長さ|尺|時間"),
    ("bad", "(赤|青|緑|黒|紫|オレンジ|茶|金|銀|灰|グレー)色?(?:く|い|字)?"),
    ("color", "(白|黄|水色|桃|ピンク)色?(?:く|い|字)?"),
    ("hue", "色味|色合い|色調|色"),
    ("bright", "明る(?:く|めに?|い感じ)"), ("dark", "暗(?:く|めに?|い感じ)"),
    ("up", "上げ|あげ|アップ|大き(?:く|め|な(?=音|文字|字幕))|強(?:く|め)|高く|増やし|でかく"),
    ("down", "下げ|さげ|ダウン|小さ(?:く|め|な(?=音|文字|字幕))|弱(?:く|め)|低く|減らし|落とし|抑え|絞っ"),
    ("fast", "速(?:く|めに?)|早(?:く|めに?)"), ("double", "早送り"),
    ("slow", "遅(?:く|めに?)|ゆっくり(?:め)?に?|スロー(?:モーション|再生)?"),
    ("vivid", "鮮やかに?|ビビッドに"), ("deep", "濃(?:く|いめに?|いめ)"), ("pale", "(?:薄|淡)(?:く|めに?)"),
    ("short", "短く|縮め"),
    # どうする
    ("mute", "無音|ミュート|消音|サイレント"),
    ("drop", "カット|削除|消去|消し|切っ|切り取っ|切り取り|切り落とし|削っ|削り|除い|取り除い|取っ|外し|抜い|飛ばし|省い|捨て|なくし|無くし"
             "|いら(?:ない|ん)|いりません|要りません|要ら(?:ない|ん)|不要|なし|無し|やめ|オフ"),
    ("keep", "残し|使っ|使う|切り出し|抜き出し"),
    ("move", "移動|移し|持って(?=[きい])|もって(?=[きい])|ずらし|回し|置い"),
    ("add", "入れ|いれ|付け|つけ|追加|出し|表示|書い|載せ|のせ|重ね|足し"),
    ("change", "変え|替え|変更|直し|修正|調整|設定|再生|流し"),
    ("edge", rf"({_HEAD}|(?:一番|いちばん)?前)|({_TAIL}|(?:一番|いちばん)?(?:後ろ|うしろ))"),
    ("side", "人物|人だけ|顔|上下|左右|(?:画面の)?(?:右側|左側|上側|下側|右|左)|周り|まわり|端"),
    ("pos", "(?:画面の?)?(上|下|中央|真ん中|まんなか|中心)(?:の(?:ほう|方|あたり|部分))?"),
    ("number", _N),
    ("this", "(?:この|今の|さっきの|前の)?(?:動画|映像|画面|写真|画像|ムービー|作品|クリップ|場面|シーン|カット)"),
    # 意味を変えない語
    ("only", "だけ|のみ"),
    ("polite", "(?:ください|下さい)(?:ますか|ませんか)?|(?:ほしい|欲しい)(?:です|んですが)?|(?:もらえ|いただけ|頂け|もらう|いただく)(?:る|ますか|ますでしょうか|ませんか)?(?:と(?:助かります|助かる|うれしいです|嬉しいです|ありがたいです))?"
               "|いただきたい(?:です)?|くれ(?:る|ますか|ない|ませんか)?|を?お願い(?:します|いたします|できますか)?|でき(?:ますか|ますでしょうか|る|ませんか)|です|ます|でしょうか|こと(?=でき|は)|か(?=[?。]|$)|[ねよなー〜?]+"),
    ("filler", "あの[ーう]*|え[ー〜]*っ?と[ー〜]*|えー+|うーん|(?:すみません|すいません|ごめん)(?:が)?|なんか|じゃあ?|それでは|まずは?|次に|それから|そして|それと|あとは?|さらに|ついでに|やっぱり?|できれば|とりあえず"
               "|(?:もっと|もう少し|もうちょっと|もうちょい|少し|すこし|ちょっと|ちょい|かなり|だいぶ|すごく|めっちゃ|ぐっと|気持ち)"+"|くらい|ぐらい|ほど|きれいに|ちゃんと"),
    ("and", "という|っていう|って|と"), ("to", "に|へ"), ("particle", "を|は|も|の|が|で"),
    ("stop", r"[、。,.!・+&]+"),
)]
_BESIDE = re.compile("の?(?:(直前|前|手前)|(直後|後ろ|後|あと|次))(?=[にへ])")
_BETWEEN = re.compile("の?(?:間|あいだ)")
# 動詞のあとの活用。ここで 1 つの頼みが終わる
_END = re.compile("(?:し|させ|やっ|(?<=持って)(?:き|い[っき]?)|(?<=もって)(?:き|い[っき]?))?(?:て(?:み(?:て|たい)|おいて|しまって)?|で(?:みて|おいて)|(?<=つない)で|(?<=繋い)で|たい|とい?て|ちゃって)"
                  "|する|します|しましょう|しよう|(?<=[^き])(?:に|で)?お願い(?:します|できますか)?")
_ACTIONS = frozenset(("glide", "hush", "steady", "fill", "margin", "whole", "zoom", "effect", "tone", "turn", "mirror", "size", "fps", "speed", "times", "level", "both", "fadein", "fadeout", "fade", "cross", "swap", "dup", "split",
                      "bad", "color", "bright", "dark", "up", "down", "fast", "double", "slow", "vivid", "deep", "pale", "short", "mute", "drop",
                      "keep", "move", "add", "goal", "quote", "pos", "purpose", "sort", "connect", "number"))
_VERBS = _ACTIONS | {"change", "reverse", "to", "particle", "polite", "soft"}
_TIMES = ("range", "since", "until", "head", "tail", "half")

# かなで書いた語と、よくある打ち間違い。chat_commands の読み方にも渡せるよう、字幕の外だけを直す。
_SPELLED = [(re.compile(a), b) for a, b in (
    ("(?:(?<=場面を)|(?<=番目を)|(?<=カットを))もう(?:一度|一回|1度|1回)(?:流し|見せ|再生し|入れ)(?=て)", "複製し"), ("(?<=シーンを)もう(?:一度|一回|1度|1回)(?:流し|見せ|再生し|入れ)(?=て)", "複製し"),
    ("じまく", "字幕"), ("てろっぷ", "テロップ"), ("(?<![ぁ-ん])かっと(?=し|$|[、。])", "カット"), ("(?<=を)かっと", "カット"), ("おんりょう", "音量"), ("ぼりゅーむ", "ボリューム"),
    ("すぴーど", "スピード"), ("ものくろ", "モノクロ"), ("せぴあ", "セピア"), ("(?<![ぁ-ん])しろくろ", "白黒"), ("ふぇーど", "フェード"),
    ("あかるく", "明るく"), ("(?<![ぁ-ん])くらく(?=し|$|[、。])", "暗く"), ("明く(?=し|$)", "明るく"), ("(?<=[0-9])倍[即側測]", "倍速"),
    ("(?:字幕|テロップ|文字|字)[がは]?(?:ちょっと|少し|なんか)?(?:でか|大き)(?:すぎ(?:る|ます)?|過ぎる)$", "字幕を小さくして"),
    ("(?:字幕|テロップ|文字|字)[がは]?(?:ちょっと|少し|なんか)?小さ(?:すぎ(?:る|ます)?|過ぎる|くて読めない)$", "字幕を大きくして"),
    ("(?:BGM|音楽|曲)を?(?:別|ほか|他|違う)の?(?:もの|やつ|曲)?に(?:変え|替え|し)て", "BGMを変えて"),
    ("^(?:音は?)?(?:人の)?声だけ(?:を)?(?:残|に)して$", "BGMを消して"),
    ("^(?:もっと|もう少し|もうちょっと|少し)?(?:画面|映像|動画|色)?(?:に|の)?メリハリを?(?:つけ|付け|出し|だし)て$", "コントラストを強くして"),
    ("色味", "色"),
    ("(?:TikTok|ティックトック|(?:YouTube)?ショート|リール)(?:の)?(?:サイズ|用|向け)(?=に)", "スマホ用"),
    ("しt(?=$|[、。])", "して"), ("ビージーエム|びーじーえむ|ミュージック|曲(?=の(?:音|ボリューム)|[をは]|なし)", "BGM"),
    ("フェードイン(?:と|、|・|/|&)?アウト", "フェードインとフェードアウト"))]
_ASPECTS = ("9:16", "16:9")
# 頼みの前に書いた理由（音が小さいので、暗いから）。何の話かが書いてあれば、頼みの相手として残す。
_REASON = re.compile("(?:^|(?<=[、。]))(?:(字幕|文字|テロップ|音楽|BGM|音声|(?:人の|話し)?声|音|動き|色|テンポ)(?:の(?:文字|音|音量|大きさ))?[がは]?)?(?:もう|ちょっと|少し|なんか|すごく|全体的に)*"
                     "(?:(?:暗|明る|長|短|遅|早|速|大き|小さ|でか|うるさ|まぶし|眩し|薄|濃|見づら|見にく|聞こえにく|読みにく|読みづら|派手|地味)(?:い|すぎる|過ぎる|すぎ|くて(?:見えない|読めない|聞こえない))?"
                     "|見えない|読めない|聞こえない|完成した|できた|できあがった)(?:ん|な)?(?:です)?(?:ので|から|んで|ため)、?", re.I)
_NEEDLESS = re.compile("(?<=秒)(?:間)?(?:は|が)?(?:いらない|要らない|不要な)(?:ので|から)、?(?=消|カット|切|削)")
# 「」を付けずに書いた字幕の文（こんにちはという字幕を付けて、字幕を入れて：こんにちは）
_ADDS = "(?:入れ|いれ|付け|つけ|追加し|出し|表示し|載せ|のせ|書い)て"
_WORDS_FIRST = re.compile("^([^、。「」]{1,40}?)(?:っていう|ていう|という|って)(字幕|テロップ|文字)(を?"+_ADDS+".*)$")
_WORDS_AFTER = re.compile("^(?:字幕|テロップ|文字)(?:で|に)([^「」、。]{1,40}?)(?:って|と)("+_ADDS+".*)$")
_WORDS_ONLY = re.compile("^(?:字幕|テロップ):([^「」]{1,40})$")
# 今の文を言い直した頼み（「朝」じゃなくて「夕方」にして）
_INSTEAD = re.compile("([\ue000-\uf8ff])(?:じゃなく|ではなく)て?、?([\ue000-\uf8ff])(?:に|へ)?(?:して|変えて|直して)?")
_WORDS_LAST = re.compile("^((?:字幕|テロップ|文字)を?"+_ADDS+"(?:ください|下さい)?)(?:[。、]|:)+([^「」]{1,40})$")


# BGM の様子だけを伝えた文（音楽がうるさい）
_LOUD_MUSIC = re.compile("(?:BGM|音楽|曲)(?:の(?:音量?|ボリューム))?(?:が|は)?(?:ちょっと|少し|かなり|すごく|なんか|とても)*"
                         "(?:((?:うるさ|大き|でか)(?:い|すぎる|過ぎる))|(?:小さ|聞こえな|聞こえにく)(?:い|すぎる|過ぎる))(?:です|んだけど|んですけど|かも)?[ねよな。!〜ー]*", re.I)


@dataclass
class Order:
    """1 つの頼み。clips は、名指しされたクリップ（番号、-1 は最後、0 は真ん中、"all" は全部）。fresh は、ほかの読み方では掛けられないか。"""
    kind: str
    clips: list = field(default_factory=list)
    times: list = field(default_factory=list)
    value: object = None
    fresh: bool = True
    told: bool = False  # 様子だけを伝えた文から読んだ頼みか。すぐには掛けず、提案として見せる


def plain_spelling(text):
    """かなで書いた語と打ち間違い（じまく、かっと、2倍即）を、編集の言葉に直す。字幕の文は変えない。"""
    if len(text) > _LIMIT:
        return text
    parts = re.split('(「[^」]*」|『[^』]*』|"[^"]*")', text)
    for i in range(0, len(parts), 2):
        part = parts[i].replace("しｔ", "して")
        for wrong, right in _SPELLED:
            part = wrong.sub(right, part)
        parts[i] = part
    return "".join(parts)


def _prepared(text):
    """読む前の文と、「」で書いた文の一覧を返す。「」の所は、1 文字の印に置き換える。"""
    quotes = []
    def keep(m):
        quotes.append(next(g for g in m.groups() if g is not None))
        return chr(0xe000+len(quotes)-1)
    text = text.strip()
    if not re.search('[「『"]', text):
        t = re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))
        if m := _WORDS_FIRST.match(t):
            text = f"「{m[1]}」と{m[2]}{m[3]}"
        elif m := _WORDS_LAST.match(t):
            text = f"字幕「{m[2]}」"
        elif m := _WORDS_AFTER.match(t):
            text = f"字幕「{m[1]}」を{m[2]}"
        elif m := _WORDS_ONLY.match(t):
            text = f"字幕「{m[1]}」"
    text = re.sub('「([^「」]*)」|『([^『』]*)』|"([^"]*)"', keep, text)
    text = re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))
    text = _INSTEAD.sub(r"\1を\2に変えて", plain_spelling(text))
    text = re.sub(f"({_HEAD})と(?={_TAIL}の({_CLIP}))", r"\1の\2と", text)
    text = re.sub("(?:一番|いちばん)(?=[上下])", "", text)
    text = re.sub(r"(?<!\d)(\d{1,2}):([0-5]\d)(?=から|まで|以降|より|[~〜-]|秒|の|$)",
                  lambda m: m[0] if m[0] in _ASPECTS else f"{int(m[1])*60+int(m[2])}秒", text)
    text = _written_numbers(_plain_seconds(_ordinals(re.sub("([一二三四五六七八九])(?=場面目|シーン目)", lambda m: str("一二三四五六七八九".index(m[1])+1), text))))
    text = _NEEDLESS.sub("を", _REASON.sub(lambda m: (m[1]+"を") if m[1] else "", text))
    return text, quotes


def _clauses(text):
    """文を、頼みごとの語の並びに分ける。知らない語があれば None。"""
    clauses, now, pos = [], [], 0
    def close():
        nonlocal now
        if now:
            clauses.append(now)
        now = []
    while pos < len(text):
        last = now[-1][0] if now else ""
        if "\ue000" <= text[pos] <= "\uf8ff":
            now.append(("quote", ord(text[pos])-0xe000, None))
            pos += 1
            continue
        if last in ("clip", "edgeclip") and (m := _BESIDE.match(text, pos)):
            now.append(("beside", -1 if m[1] else 1, m))
            pos = m.end()
            continue
        if last in ("clip", "edgeclip") and (m := _BETWEEN.match(text, pos)):
            now.append(("between", None, m))
            pos = m.end()
            continue
        if (last in _VERBS or last == "joint" and now[-1][2].group().endswith("切り替え")) and any(kind in _ACTIONS or kind in ("reverse", "change", "order", "edgeclip", "clip", "only", "joint") or kind.startswith("cannot") for kind, _, _ in now) \
                and (m := _END.match(text, pos)):
            pos = m.end()
            close()
            continue
        if last.startswith("cannot") and (m := _END.match(text, pos)):
            pos = m.end()
            close()
            continue
        for kind, pattern in _TOKENS:
            if (m := pattern.match(text, pos)) and m.end() > pos:
                break
        else:
            return None
        pos = m.end()
        if kind == "stop" and any(k in _ACTIONS for k, _, _ in now):
            close()
        elif kind in ("polite", "filler", "stop"):
            if kind == "polite" and not now and not clauses:
                return None
        else:
            now.append((kind, next((g for g in m.groups() if g), None), m))
    close()
    return clauses


def _where(tokens):
    """クリップの名指しと、時間の範囲を取り出す。"""
    clips, times, known = [], [], True
    for kind, value, m in tokens:
        if kind == "clip":
            clips.append(int(value))
            known = known and bool(re.match(r"\d+(?:番|本目|カット目|つ目|個目)", m.group()))
        elif kind == "edgeclip":
            clips.append(1 if m[1] else -1 if m[2] else 0)
            known = known and bool(re.fullmatch("(?:最初|先頭|最後|末尾)のクリップ", m.group())) and any(kind == "half" for kind, _, _ in tokens)
        elif kind == "all":
            clips.append("all")
            known = known and bool(re.search("全部|全体|すべて|全クリップ", m.group()))
        elif kind in _TIMES:
            times.append((kind, value if kind == "half" else tuple(float(g) for g in m.groups() if g)))
    return clips, times, known


def _size(tokens):
    m = next((m for kind, _, m in tokens if kind == "size"), None)
    if m is None:
        purpose = next(m for kind, _, m in tokens if kind == "purpose")
        return "tall" if re.match("スマホ|携帯|TikTok|ティックトック|リール|ショート|(?:インスタの)?ストーリー", purpose[1], re.I) else "wide" if purpose[1] != "インスタ" else None
    if m[7]:
        return int(m[7]), int(m[8])
    return next(name for i, name in enumerate(("tall", "wide", "square", "full", "hd", "large"), 1) if m[i])


_CANNOT = {
    "reverse": "逆再生は、「逆再生にして」「2番を逆再生して」のように、それだけを送ってください。"+_NOTHING+"場面の一部だけを逆再生にするときは、「2つに分ける」で分けてから、番号で送ってください。",
    "crop": "画面の一部の切り抜きは、動画編集ではできません。"+_NOTHING+"時間を切り取るときは「最初の3秒をカットして」、画面の縦横は「縦長にして」のように送ってください。",
    "tint": "その色に寄せる直しは、動画編集ではできません。"+_NOTHING+"選べるのは「暖かい色にして」「冷たい色にして」「夕方っぽくして」「夜っぽくして」「古い映画みたいにして」です。",
    "cast": "映像の色かぶりを、測って直すことはできません。"+_NOTHING+"赤みや黄色みを抑えるときは「冷たい色にして」、青みを抑えるときは「暖かい色にして」、"
            "前に付けた色を外すときは「エフェクトをなしにして」と送ってください。",
    "turn": "回せるのは、90 度ずつです。"+_NOTHING+"「右に90度回して」「左に90度回して」「180度回して」のように送ってください。",
}


def _order(tokens):
    """1 つの頼みの語の並びから、Order を作る。意味が決まらなければ None。"""
    kinds = {kind for kind, _, _ in tokens}
    has = kinds.intersection
    named = [i for i, token in enumerate(tokens) if token[0] == "edgeclip"]
    if tokens[-1][0] == "this" or any(i and tokens[i-1][0] in ("this", "clip", "particle", "all") and "clip" not in [t[0] for t in tokens[i+1:]] and tokens[i-1][2].group().endswith("の") or
                                      i > 1 and tokens[i-1][2].group() == "の" and tokens[i-2][0] in ("this", "clip", "all") for i in named):
        return None  # 「モノクロの映像」は絵の説明、「2番の最後のシーン」は、クリップの中の話かクリップの名前かが決まらない
    clips, times, known = _where(tokens)
    if times and ("all" in clips or len(times) > 1 and len(clips) > 1):
        return None  # 「全部の後半」や「最後のクリップの後半と最初のクリップの前半」は、組み合わせが決まらない
    if any(kind == "drop" and re.match("いら|要ら|不要", m.group()) and {k for k, _, _ in tokens[i+1:]} - {"to", "particle"} for i, (kind, _, m) in enumerate(tokens)):
        return None  # 「最後のシーンがいらないので後半をカット」の前半は、理由の句
    edges = {("start" if m[1] else "end") for kind, _, m in tokens if kind == "edge"}
    beside = next((value for kind, value, _ in tokens if kind == "beside"), 0)
    def order(kind, value=None, fresh=True):
        return Order(kind, clips, times, value, fresh or not known)
    def alone(*allowed):
        """ほかの意味の語が残っていないか。残っていれば、読み飛ばさずに読めないことにする。"""
        return kinds <= {"clip", "edgeclip", "all", "this", "to", "and", "particle", "only", "change", *allowed}
    if cannot := next((kind[7:] for kind in kinds if kind.startswith("cannot:")), ""):
        return None if times else order("cannot", _CANNOT[cannot])
    if "turn" in kinds and not _turned(next(m.group() for kind, _, m in tokens if kind == "turn")):
        return None if times else order("cannot", _CANNOT["turn"])
    if any(kind == "tone" and _DISLIKED.match(m.string[m.end():]) for kind, _, m in tokens):
        return None if times else order("cannot", _CANNOT["cast"])
    if has(("fill", "margin", "whole")) and alone("fill", "margin", "whole", "drop", "add"):
        if times or "margin" in kinds and not has(("drop", "add")) or {"fill", "margin", "drop"} <= kinds:
            return None
        return order("fill", "whole" not in kinds and "add" not in kinds and not ("fill" in kinds and "drop" in kinds))
    if "glide" in kinds and alone("glide", "drop", "add"):
        way = next(m[1] for kind, _, m in tokens if kind == "glide")
        if times or way is None and "drop" not in kinds:
            return None
        return order("adjust_to", {"glide": GLIDES[0] if "drop" in kinds else GLIDES[2] if way in ("縮小", "ズームアウト") else GLIDES[1]})
    if "steady" in kinds and alone("steady", "drop", "down", "add", "soft"):
        fixed = next(m for kind, _, m in tokens if kind == "steady")
        if not times and (fixed[1] or fixed.group().endswith("直") or has(("drop", "down"))):
            return order("adjust_to", {"steady": not (fixed[1] and "drop" in kinds)})
        return None
    if "hush" in kinds and alone("hush", "drop", "down", "add"):
        cut = next(m[1] for kind, _, m in tokens if kind == "hush")  # 「音のノイズ軽減をやめて」は、元に戻す頼み
        if not times and (cut and "down" not in kinds or not cut and has(("drop", "down"))):
            return order("adjust_to", {"hush": not (cut and "drop" in kinds)})
        return None
    if "zoom" in kinds and alone("zoom", "drop"):
        m = next(m for kind, _, m in tokens if kind == "zoom")
        if m[1] and "drop" in kinds:
            return None
        amount = float(m[1])*(100 if m[2] == "倍" else 1) if m[1] else 0
        return order("zoom", "off" if "drop" in kinds else ("out" if m[3] in ("縮小", "ズームアウト") else "in", amount))
    if "side" in kinds:
        return None
    quotes = [value for kind, value, _ in tokens if kind == "quote"]
    if quotes or "caption" in kinds:
        return _caption_order(tokens, kinds, quotes, order, alone)
    # 並べ替え
    if "swap" in kinds:
        return order("swap") if 1 <= len(clips) <= 2 and "all" not in clips and alone("swap", "order") else None
    if "order" in kinds or "sort" in kinds:
        if "reverse" in kinds and not clips and alone("order", "sort", "reverse"):
            return order("reverse")
        return order("arrange") if len(clips) > 1 and "all" not in clips and alone("order", "sort") else None
    if beside or "move" in kinds or not has(_ACTIONS) and clips and (len(clips) == 2 or edges) and tokens[-1][0] == "to":
        if not alone("move", "edge", "beside", "order") or "all" in clips:
            return None
        if beside and len(clips) == 2:
            spots = [kind for kind, _, _ in tokens if kind in ("clip", "edgeclip", "beside")]
            if spots.index("beside") == 1:  # 「3番の後ろに1番を移動して」は、あとに書いた方を動かす
                clips.reverse()
            return order("move", ("beside", beside))
        if len(clips) < 2 and len(edges) == 1 and not beside:
            return order("move", (edges.pop(), 0))
        return order("move", ("place", 0)) if len(clips) == 2 and not edges and not beside else None
    if "dup" in kinds:
        return order("dup") if alone("dup") and len(clips) < 2 and "all" not in clips else None
    # つなぎとフェード
    if has(("cross", "joint")):
        if not alone("cross", "joint", "between", "soft", "connect", "drop", "add", "fade") or times:
            return None
        if "drop" not in kinds and not has(("cross", "soft", "fade")):
            return None
        return order("join", "カット" if "drop" in kinds else "クロスフェード")
    if has(("bgm", "sound")) and "drop" not in kinds and has(("fade", "fadeout")) and alone("bgm", "sound", "fade", "fadeout", "edge", "add"):
        return order("cannot", "BGM は、動画の終わりの 2 秒で、自動で小さくなって終わります。何も変更していません。" if "bgm" in kinds else
                     "音だけを小さくして終えることはできません。何も変更していません。「最後だけフェードアウトして」と送ると、画面と音が一緒に消えます。")
    if fades := has(("fade", "fadein", "fadeout", "both")):
        if not alone("fade", "fadein", "fadeout", "both", "edge", "add", "soft", "drop") or times:
            return None
        starts = "both" in fades or "fadein" in fades or "start" in edges
        ends = "both" in fades or "fadeout" in fades or "end" in edges
        if any(kind == "this" and re.match("この|今の", m.group()) for kind, _, m in tokens):
            return None  # 選んでいるクリップだけへの頼み
        return order("fade", "off" if "drop" in kinds else "" if starts == ends else "in" if starts else "out", fresh=False)
    if edges:
        return None  # 「最後を明るく」は、どこまでかが決まらない
    # 画面と fps
    if has(("size", "purpose")):
        if clips and clips != ["all"] or times or not alone("size", "purpose", "fontsize") or not (size := _size(tokens)):
            return None
        return order("size", size)
    if "fps" in kinds:
        return order("fps", float(next(m[1] or m[2] for kind, _, m in tokens if kind == "fps"))) if alone("fps") and not times else None
    # BGM
    if "bgm" in kinds:
        level = next((m for kind, _, m in tokens if kind == "level"), None)
        if times or clips or not alone("bgm", "sound", "up", "down", "level", "drop", "mute", "add"):
            return None
        if has(("drop", "mute")):
            return order("music", "BGMを消して", fresh=False)
        if level and not has(("up", "down")):
            return order("music", "BGMを"+("半分に" if level[2] else f"{level[1]}%に"), fresh=False)
        if has(("up", "down")):
            return order("music", f"BGMを{level[1]+'%' if level and level[1] else ''}"+("上げて" if "up" in kinds else "下げて"), fresh=False)
        return order("music", "BGMを入れて", fresh=False) if "add" in kinds else None
    # 分ける、切る、残す、長さを決める
    if "split" in kinds:
        point = next((float(value) for kind, value, _ in tokens if kind == "point"), None)
        middle = has(("pos", "level", "two"))
        if times or "all" in clips or not alone("split", "point", "pos", "level", "two") or bool(point is not None) == bool(middle - {"two"}) and not ("two" in kinds and point is None):
            return None
        return order("split", point, fresh=False)
    if "goal" in kinds:
        seconds = next(float(value) for kind, value, _ in tokens if kind == "goal")
        if times or not alone("goal", "length", "short", "fast", "slow", "double", "pace"):
            return None
        return order("pace_to" if has(("fast", "slow", "double", "pace")) else "length", seconds)
    if "keep" in kinds or "only" in kinds and times and not has(_ACTIONS):
        return order("keep", fresh=not any(kind == "range" for kind, _ in times)) if (clips or times) and "all" not in clips and alone("keep", *_TIMES) else None
    if "drop" in kinds and not has(("sound", "effect", "tone", "turn", "mute", "mirror", "item", "hue")):
        return order("drop", fresh=False) if (clips or times) and "all" not in clips and alone("drop", *_TIMES) else None
    # 明るさ、色、音、速さは、値の決まりが 1 か所で済むよう、edit_clip が読む言い方に直して渡す
    say = _adjustment(tokens, kinds, alone)
    # 色の雰囲気と向きの言い方（夜っぽく、逆さまを直して）は、ここでだけ効果の名前に直せる
    return order("adjust", say, fresh=has(("tone", "turn"))) if say else None


def _caption_order(tokens, kinds, quotes, order, alone):
    """字幕の文、位置、色、大きさへの頼み。"""
    if len(quotes) == 2 and "change" in kinds and alone("quote", "caption"):
        return order("reword", tuple(quotes), fresh=False)
    if len(quotes) > 1 or not alone("quote", "caption", "fontsize", "place", "hue", "pos", "color", "bad", "up", "down", "times", "number", "add", "move", "drop", *_TIMES):
        return None
    if "drop" in kinds:
        return None if quotes or not alone("caption", "drop", *_TIMES) else order("caption", dict(caption=""), fresh=not any(m and m.group() == "字幕" for kind, _, m in tokens if kind == "caption"))
    look = {}
    if "bad" in kinds:
        return order("cannot", "字幕の色で選べるのは、白・黄・水色・桃です（赤や青は選べません）。"+_NOTHING+"例: 字幕を黄色にして")
    for kind, value, m in tokens:
        if kind == "pos":
            look["position"] = value if value in ("上", "下") else "中央"
        elif kind == "color":
            look["color"] = "桃" if value == "ピンク" else value
        elif kind in ("up", "down"):
            look["font"] = 10 if kind == "up" else -10
        elif kind == "times":
            look["font"] = f"x{value}"
        elif kind == "number":
            look["font"] = f"={m.group()}"
    if "times" in kinds and has_direction(kinds) or "number" in kinds and (has_direction(kinds) or "fontsize" not in kinds) or "times" in kinds and "fontsize" not in kinds:
        return None
    if quotes:
        if not has_words(kinds):
            return None  # 「」だけの文は、字幕にする頼みかどうかが決まらない
        return order("caption", dict(look, caption=quotes[0]), fresh=bool(look) or "caption" not in kinds)
    return order("caption", look) if look and "add" not in kinds or look and "pos" in kinds else None


def has_words(kinds):
    return bool(kinds & {"caption", "add", "pos", "color"} or kinds & set(_TIMES) and kinds & {"change", "to"})


def has_direction(kinds):
    return bool(kinds & {"up", "down"})


def _turned(said):
    """回す、上下を返す頼みの、効果の名前。90 度ずつでなければ空。"""
    if re.search("反転|ひっくり", said):
        return "上下反転"
    if re.search("逆(?!回|時)|さかさま", said):  # 上下が逆に撮れた映像は、半分回すと直る。返すだけだと、左右が逆になる
        return "半回転"
    degrees = int(found[0]) if (found := re.search(r"\d+", said)) else 90
    if degrees == 180:
        return "半回転"
    left = "左" in said or "反時計" in said
    return {90: ("右回転", "左回転")[left], 270: ("左回転", "右回転")[left]}.get(degrees, "")


def _adjustment(tokens, kinds, alone):
    """明るさ、色、音、速さへの頼みを、edit_clip が読む短い言い方に直す。決まらなければ空を返す。"""
    given = {kind: m for kind, _, m in tokens}
    way = "上げて" if "up" in kinds else "下げて" if "down" in kinds else ""
    level = given.get("level")
    amount = "" if level is None else "半分" if level[2] else level[1]+"%"
    def only(*allowed):
        return alone(*allowed, *_TIMES)
    if "sound" in kinds:
        if "mute" in kinds or "drop" in kinds:
            return "音を消して" if only("sound", "mute", "drop") else ""
        if not only("sound", "up", "down", "level", "times"):
            return ""
        if times := given.get("times"):
            return f"音量を{times[1]}倍に" if not way else ""
        if way:
            return "" if amount == "半分" else f"音量を{amount}{way}"
        return f"音量を{amount}に" if amount else ""
    if "mute" in kinds:
        return "音を消して" if only("mute") else ""
    if "item" in kinds:
        name = given["item"].group()
        number = given.get("number")
        if not only("item", "up", "down", "level", "number") or amount == "半分" and way:
            return ""
        value = amount or (number.group() if number else "")
        return f"{name}を{value}{way or 'に'}" if value or way else ""
    if "mirror" in kinds:
        return ("左右反転を外して" if "drop" in kinds else "左右反転して") if only("mirror", "drop") else ""
    if "tone" in kinds:
        name = _TONES[next(at for at, said in enumerate(given["tone"].groups()) if said)]
        return name+("を外して" if "drop" in kinds else "にして") if only("tone", "drop", "add", "hue", "up") else ""
    if "turn" in kinds:
        name = "回転" if "drop" in kinds and not re.search(r"\d|上下|右|左", given["turn"].group()) else _turned(given["turn"].group())
        return name+("を外して" if "drop" in kinds else "にして") if name and only("turn", "drop", "bad") else ""
    if "effect" in kinds:
        name = {"白": "モノクロ", "ぼ": "ぼかし"}.get(given["effect"][1][0], given["effect"][1])
        return name+("を外して" if "drop" in kinds else "にして") if only("effect", "drop", "add", "hue") else ""
    if kinds >= {"hue", "drop"}:
        return "モノクロにして" if only("hue", "drop") else ""
    if "hue" in kinds or kinds & {"vivid", "deep", "pale"}:
        if not only("hue", "vivid", "deep", "pale", "up", "down") or len(kinds & {"vivid", "deep", "pale"}) > 1:
            return ""
        return "彩度を上げて" if "deep" in kinds else "彩度を下げて" if "pale" in kinds else "鮮やかにして" if "vivid" in kinds else ""
    if kinds & {"bright", "dark"}:
        return ("明るくして" if "bright" in kinds else "暗くして") if only("bright", "dark") and not {"bright", "dark"} <= kinds else ""
    if kinds & {"speed", "pace", "fast", "slow", "double"}:
        if not only("speed", "pace", "fast", "slow", "double", "up", "down", "times"):
            return ""
        if speed := given.get("speed"):
            return "" if kinds & {"up", "down", "slow"} else "0.5倍速" if speed[3] else f"{speed[1] or speed[2] or 2}倍速"
        if times := given.get("times"):
            return f"{times[1]}倍速" if not kinds & {"up", "down", "slow"} else ""
        if "double" in kinds:
            return "2倍速"
        faster, slower = bool(kinds & {"fast", "up"}), bool(kinds & {"slow", "down"})
        return "" if faster == slower else "速くして" if faster else "遅くして"
    if "times" in kinds and only("times"):
        return given["times"][1]+"倍速"
    return ""


@lru_cache(maxsize=64)
def read(text):
    """頼みの並び（Order の組）を返す。1 つでも読めない所があれば None。"""
    if told := _LOUD_MUSIC.fullmatch(unicodedata.normalize("NFKC", text).strip()):
        return (Order("music", value="BGMを下げて" if told[1] else "BGMを上げて", told=True),)
    if not text or len(text) > _LIMIT:
        return None
    source, reasoned = text, bool(_REASON.search(text))
    text, quotes = _prepared(text)
    clauses = _clauses(text)
    if not clauses:
        return None
    orders = []
    for tokens in clauses:
        one = _order(tokens)
        if one is None and orders and orders[-1].kind == "caption" and {"color", "pos", "up", "down"} & {kind for kind, _, _ in tokens}:
            one = _order([("caption", None, None), *tokens])  # 「字幕を大きくして、黄色にして」の後ろの頼みも、字幕の話
        if one is None:
            return None
        if one.kind == "caption" and isinstance(one.value.get("caption"), int):
            one.value["caption"] = quotes[one.value["caption"]]
        elif one.kind == "reword":
            one.value = tuple(quotes[at] for at in one.value)
        orders.append(one)
    if len(orders) == 1 and asks_shrink(source):
        orders[0].fresh = False  # 「3秒に縮めて」には、決まった読み方がある
    if len(orders) > 1:
        if any(one.kind == "cannot" for one in orders):
            return None  # できる頼みと並んだときは、できる分を掛けて、できなかった分を返事に書く読み方に任せる
        if any(one.clips and one.kind in ("drop", "keep") and any(re.search("飛ばし|残し|除い|外し|省い", m.group()) for kind, _, m in tokens if kind in ("drop", "keep"))
               for one, tokens in zip(orders, clauses)):
            return None  # 「最初の動画は飛ばして、明るくして」は、変えない動画の話かもしれない
        if any(one.kind == "drop" and one.clips for one in orders) and any("all" in one.clips for one in orders):
            return None  # 「全部明るくして、3番は除いて」は、3 番だけ変えない頼みかもしれない
        if any(one.kind == "keep" and any(kind == "range" for kind, _ in one.times) for one in orders):
            return None  # 残した区間の中の秒か、残す前の秒かが決まらない
        if reasoned and any(one.clips for one in orders):
            return None  # 「暗すぎるので明るくして、3番を暗くして」は、どのクリップが暗いのかが決まらない
    return tuple(orders)


def fresh(orders, movie):
    """この読み方でしか掛けられない頼みが入っているか。"""
    return any(one.fresh or one.kind == "fade" and len(movie.clips) > 1 and not one.clips for one in orders)


def newer(text):
    """拡大、カメラの動き、余白、音のノイズ軽減だけの頼みか。ほかの読み方は、この頼みを読み飛ばす。"""
    orders = read(text)
    return bool(orders) and all(one.kind in ("zoom", "fill", "adjust_to") for one in orders)


def beyond(orders, movie, row):
    """番号を書かない「3秒から5秒を」が、選んでいるクリップより長く、動画全体の秒で書かれているか。"""
    if len(movie.clips) < 2 or not 0 <= row < len(movie.clips):
        return False
    return any(not one.clips and one.times and all(kind != "half" for kind, _ in one.times)
               and max(value[-1] for _, value in one.times) > movie.clips[row].duration+.05 for one in orders)


def apart(orders):
    """「全体を明るくして、2番をモノクロにして」のように、相手の違う頼みが並んでいるか。"""
    return len({tuple(one.clips) for one in orders if one.clips}) > 1 and not any(one.times for one in orders)


def names_clips(orders):
    """クリップ（場面）の 1 つずつを区別する頼みか。"""
    return any(name != "all" for one in orders for name in one.clips) or any(one.kind in ("reverse", "join") for one in orders)


def cut_at_scenes(movie, seconds):
    """場面ごとの秒数 seconds の切れ目で、つながったままの 1 本の動画を分ける。長さが合わなければ、そのまま返す。"""
    if len(movie.clips) != 1 or len(seconds) < 2:
        return movie
    clip = movie.clips[0]
    if (clip.start, clip.end) != (0, clip.length) or abs(sum(seconds)*1000-clip.length) > 100*len(seconds):
        return movie
    clips, point, scale = [], 0, clip.length/sum(seconds)
    for one in seconds[:-1]:
        point += one
        left, clip = split_through(clip, round(point*scale))
        clips.append(left)
    return replace(movie, clips=(*clips, clip))


class NoCaption(ValueError):
    """字幕の無い動画に、字幕の見た目だけを頼まれた。"""


class _Work:
    """頼みを順に掛ける途中の動画。番号は、文を送る前の並びで数える（2番を消して3番を明るく、の 3 番が動かないように）。"""
    def __init__(self, movie, row):
        self.before, self.movie = movie, movie
        self.items = list(enumerate(movie.clips))
        self.chosen, self.told, self.named = row, [], None

    def number(self, name):
        count = len(self.before.clips)
        if name == 0:
            if count % 2 == 0 or count < 3:
                raise ValueError(f"クリップが {count} つなので、真ん中を 1 つに決められません。{_NOTHING}「2番」のように、番号で送ってください。")
            return count//2
        at = count-1 if name == -1 else name-1
        if not 0 <= at < count:
            raise ValueError(f"{name}番のクリップはありません。いまは {count} 番までです。{_NOTHING}")
        return at

    def targets(self, one):
        """頼みの相手のクリップ。名指しが無ければ、同じ文で前に名指ししたクリップか、選んでいるクリップ。"""
        if "all" in one.clips:
            return list(range(len(self.before.clips)))
        if one.clips:
            found = [self.number(name) for name in one.clips]
            self.named = found
            return found
        return self.named or [self.chosen]

    def piece(self, at):
        """at 番のクリップの、いまの場所。"""
        found = [i for i, (owner, _) in enumerate(self.items) if owner == at]
        if not found:
            raise ValueError(f"{at+1}番のクリップは、同じ文で切り取ることになっています。{_NOTHING}1 つずつ送ってください。")
        return found

    def spans(self, at, times):
        """秒の範囲を、素材の時刻の範囲に直す。秒は、送る前のクリップの、画面に出る長さで数える。"""
        clip, spans = self.before.clips[at], []
        for kind, value in times:
            long = clip.duration
            a, b = {"range": lambda v: v, "since": lambda v: (v[0], long), "until": lambda v: (0, v[0]), "head": lambda v: (0, v[0]),
                    "tail": lambda v: (long-v[0], long), "half": lambda v: (0, long/2) if v == "前半" else (long/2, long)}[kind](value)
            if not -.001 <= a < b <= long+.05:
                raise ValueError(f"選択した区間は {long:.3f} 秒です。範囲を確認してください。")
            spans.append((max(clip.start, clip.start+round(a*1000*clip.speed)), min(clip.end, clip.start+round(b*1000*clip.speed))))
        return spans

    def cut_at(self, at, point):
        """at 番のクリップを、素材の時刻 point で分ける。端なら何もしない。"""
        for i in self.piece(at):
            clip = self.items[i][1]
            if clip.start < point < clip.end:
                self.items[i:i+1] = [(at, part) for part in split_through(clip, point)]
                return

    def over_the_whole(self, one):
        """動画の頭から数えた秒の範囲を、クリップごとの範囲に直した頼みの並び。"""
        found, start, clips = [], 0, self.before.clips
        long = seconds_of(self.before)
        one = replace(one, times=[("range", {"since": lambda v: (v[0], long), "until": lambda v: (0, v[0]), "head": lambda v: (0, v[0]),
                                             "tail": lambda v: (long-v[0], long)}.get(kind, lambda v: v)(value)) for kind, value in one.times])
        for at, clip in enumerate(clips):
            if at and clip.join == "クロスフェード":
                start -= min(clips[at-1].duration/3, clip.duration/3, clip.overlap_ms/1000)
            for _, (a, b) in one.times:
                low, high = max(0, a-start), min(clip.duration, b-start)
                if high-low > .05:
                    found.append(replace(one, clips=[at+1], times=[("range", (low, high))]))
            start += clip.duration
        if not found or any(b > start+.05 or a >= b for _, (a, b) in one.times):
            raise ValueError(f"動画は合わせて {start:.2f} 秒です。範囲を確認してください。{_NOTHING}")
        self.told.append("・".join(f"{a:g}〜{b:g}秒" for _, (a, b) in one.times)+"を、動画の頭から数えて直しました。")
        return found

    def change(self, one, make):
        """相手のクリップ（範囲があれば、その部分だけ）を make で変える。make が None を返したら取り除く。"""
        if beyond([one], self.before, self.chosen) and not self.named:
            for part in self.over_the_whole(one):
                self.change(part, make)
            self.named = None
            return
        for at in self.targets(one):
            spans = self.spans(at, one.times)
            parts = {i: make(self.items[i][1]) for i in self.piece(at)} if not spans else None
            if spans:
                # 変わらない頼みで、分けただけの変更を残さない
                same = all(make(self.items[i][1]) == self.items[i][1] for i in self.piece(at))
                if same:
                    continue
                for point in (point for span in spans for point in span):
                    self.cut_at(at, point)
                parts = {i: make(self.items[i][1]) for i in self.piece(at)
                         if any(a <= self.items[i][1].start and self.items[i][1].end <= b for a, b in spans)}
            self.items = [(owner, parts.get(i, clip)) for i, (owner, clip) in enumerate(self.items) if parts.get(i, clip) is not None]

    def apply(self, one):
        getattr(self, "do_"+one.kind)(one)

    def names(self, one):
        return "・".join(f"{at+1}番" for at in self.targets(one))

    def do_cannot(self, one):
        raise ValueError(one.value)

    def do_adjust(self, one):
        self.change(one, lambda clip: edit_clip(clip, one.value)[0])

    def do_drop(self, one):
        self.change(one, lambda clip: None)
        if not self.items:
            raise ValueError("切り取ると動画が残りません。"+_NOTHING)
        whose = "" if beyond([one], self.before, self.chosen) and not self.named else f"{self.names(one)}の"
        self.told.append(f"{whose}{'書いた区間' if one.times else 'クリップ'}を切り取りました。")

    def do_keep(self, one):
        if beyond([one], self.before, self.chosen) and not self.named:
            parts = self.over_the_whole(one)
            self.items = [item for item in self.items if any(part.clips == [item[0]+1] for part in parts)]
            for part in parts:
                spans = self.spans(part.clips[0]-1, part.times)
                for point in spans[0]:
                    self.cut_at(part.clips[0]-1, point)
            inside = [(part.clips[0]-1, *self.spans(part.clips[0]-1, part.times)[0]) for part in parts]
            self.items = [(owner, clip) for owner, clip in self.items if any(owner == at and a <= clip.start and clip.end <= b for at, a, b in inside)]
            self.told.append("書いた区間だけを残しました。")
            return
        targets = self.targets(one)
        if one.clips and not one.times:
            self.items = [(owner, clip) for owner, clip in self.items if owner in targets]
            self.told.append(f"{self.names(one)}だけを残しました。")
            return
        for at in targets:
            spans = self.spans(at, one.times)
            for point in (point for span in spans for point in span):
                self.cut_at(at, point)
            self.items = [(owner, clip) for owner, clip in self.items
                          if owner != at or any(a <= clip.start and clip.end <= b for a, b in spans)]
        self.told.append("書いた区間だけを残しました。")

    def do_length(self, one):
        targets = self.targets(one)
        if len(self.before.clips) > 1 and not one.clips or len(targets) > 1:
            raise ValueError("クリップが 2 つ以上あるときは、全体の長さを決めて縮められません。"+_NOTHING+"「2番を3秒にして」のように、クリップの番号を書いて送ってください。")
        clip = self.before.clips[targets[0]]
        if clip.still and clip.duration <= one.value <= (clip.length-clip.start)/clip.speed/1000:  # 画像には、終わりが無い
            for i in self.piece(targets[0]):
                self.items[i] = targets[0], replace(self.items[i][1], end=clip.start+round(one.value*clip.speed*1000))
            self.told.append(f"{targets[0]+1}番の画像を {one.value:g} 秒にしました。")
            return
        if abs(one.value-clip.duration) < .005:
            raise ValueError(f"{targets[0]+1}番の長さは、もう {one.value:g} 秒です。{_NOTHING}")
        if one.value >= clip.duration:
            hold = f"、最後の絵を止めて伸ばすときは「{targets[0]+1}番の最後を{round(one.value-clip.duration, 1):g}秒止めて」" if .1 <= one.value-clip.duration <= 60 else ""
            raise ValueError(f"いまの長さは {clip.duration:.2f} 秒です。動画編集では、{one.value:g} 秒には伸ばせません。{_NOTHING}ゆっくり見せるときは「ゆっくりにして」{hold}と送ってください。行って戻る動きで 2 倍の長さにするときは「往復させて」です。")
        if one.value < .05:
            raise ValueError("0.05 秒より短くはできません。"+_NOTHING)
        self.do_keep(Order("keep", one.clips, [("until", (one.value,))]))
        self.told[-1] = f"最初の {one.value:g} 秒だけを残しました。早送りで縮めるときは、元に戻してから「{one.value:g}秒になるように速くして」と送ってください。"

    def do_pace_to(self, one):
        targets = self.targets(one)
        if len(self.before.clips) > 1 and not one.clips:
            targets = range(len(self.before.clips))
        total = sum(self.before.clips[at].duration for at in targets)
        for at in targets:
            speed = round(self.before.clips[at].speed*total/one.value, 3)
            if not .5 <= speed <= 2:
                raise ValueError(f"いまの長さは {total:.2f} 秒なので、{one.value:g} 秒にするには {total/one.value:.2f} 倍の速さになります。速さは 0.5〜2 倍なので、{total/2:.1f}〜{total*2:.1f} 秒で送ってください。{_NOTHING}")
            for i in self.piece(at):
                self.items[i] = at, replace(self.items[i][1], speed=speed)

    def do_split(self, one):
        targets = self.targets(one)
        clip = self.before.clips[targets[0]]
        point = (clip.start+clip.end)//2 if one.value is None else clip.start+round(one.value*1000*clip.speed)
        if not clip.start+50 <= point <= clip.end-50:
            raise ValueError(f"選択したクリップは {clip.duration:.2f} 秒です。その中の位置を送ってください。{_NOTHING}")
        self.cut_at(targets[0], point)
        self.told.append(f"{(point-clip.start)/clip.speed/1000:g} 秒の所で分けました。")

    def many(self, least=2):
        if len(self.before.clips) < least:
            raise ValueError("クリップは 1 つだけなので、並べ替えられません。"+_NOTHING+"「5秒で分割して」のように分けると、並べ替えられます。")

    def group(self, at):
        return [self.items[i] for i in self.piece(at)]

    def do_arrange(self, one):
        self.many()
        order = [self.number(name) for name in one.clips]
        if sorted(order) != list(range(len(self.before.clips))):
            raise ValueError(f"並べ替えるときは、1番から{len(self.before.clips)}番までを、1 回ずつ全部書いてください。{_NOTHING}")
        self.items = [item for at in order for item in self.group(at)]
        self.told.append("・".join(f"{at+1}番" for at in order)+"の順に並べ替えました。")

    def do_reverse(self, one):
        self.many()
        order = list(dict.fromkeys(owner for owner, _ in self.items))[::-1]
        self.items = [item for at in order for item in self.group(at)]
        self.told.append("クリップの順番を逆にしました。")

    def do_swap(self, one):
        self.many()
        named = self.named
        pair = [self.number(name) for name in one.clips]
        if len(pair) == 1:  # 「1番を2倍速にして2番と入れ替えて」の 1 番
            pair = [*(named or [self.chosen]), *pair]
        if len(pair) != 2 or pair[0] == pair[1]:
            raise ValueError("入れ替える 2 つのクリップを決められません。"+_NOTHING+"「1番と2番を入れ替えて」のように送ってください。")
        order = list(dict.fromkeys(owner for owner, _ in self.items))
        for at in pair:
            self.piece(at)
        a, b = (order.index(at) for at in pair)
        order[a], order[b] = order[b], order[a]
        self.items = [item for at in order for item in self.group(at)]
        self.told.append(f"{pair[0]+1}番と{pair[1]+1}番を入れ替えました。")

    def do_move(self, one):
        self.many()
        how, side = one.value
        at = self.number(one.clips[0]) if one.clips else self.targets(one)[0]
        moved = self.group(at)
        order = [owner for owner in dict.fromkeys(owner for owner, _ in self.items) if owner != at]
        if how in ("start", "end"):
            place = 0 if how == "start" else len(order)
        elif (other := self.number(one.clips[1])) == at:
            raise ValueError("移す先が、同じクリップです。"+_NOTHING)
        else:
            self.piece(other)
            place = order.index(other)+(side > 0) if how == "beside" else other
        order.insert(place, at)
        self.items = [item for owner in order for item in (moved if owner == at else self.group(owner))]
        self.told.append(f"{at+1}番を、{place+1}番目に移しました。")

    def do_dup(self, one):
        at = self.targets(one)[0]
        found = self.piece(at)
        self.items[found[-1]+1:found[-1]+1] = [(at, replace(clip, join="カット", halves="")) for _, clip in self.group(at)]
        self.told.append(f"{at+1}番を複製して、すぐ後ろに並べました。")

    def do_join(self, one):
        if len(self.items) < 2:
            raise ValueError("クリップが 1 つだけなので、つなぎ目がありません。"+_NOTHING+"「5秒で分割して」のように分けるか、動画を追加すると、つなぎ方を変えられます。")
        targets = self.targets(one) if one.clips else range(len(self.before.clips))
        if len(one.clips) == 2:
            if abs(targets[0]-targets[1]) != 1:
                raise ValueError("つなぎ目は、隣り合う 2 つのクリップで送ってください（例: 1番と2番の間をクロスフェードにして）。"+_NOTHING)
            targets = [max(targets)]
        elif targets == [0]:
            targets = [1]  # 最初のクリップの前にはつなぎ目が無いので、次とのつなぎ目を変える
        ids = set(targets)
        self.items = [(owner, replace(clip, join=one.value) if i and owner in ids else clip) for i, (owner, clip) in enumerate(self.items)]

    def do_fade(self, one):
        if not one.clips and len(self.before.clips) > 1 and one.value != "off":
            # 動画の始めと終わりの話なので、選んでいるクリップではなく、端のクリップに掛ける
            for side, i in (("in", 0), ("out", len(self.items)-1)):
                if one.value in (side, ""):
                    owner, clip = self.items[i]
                    self.items[i] = owner, with_fade(clip, side)
            return
        if one.value == "off":
            self.change(one, lambda clip: replace(clip, fade=False, fade_side=""))
        else:
            self.change(one, lambda clip: with_fade(clip, one.value))

    def do_size(self, one):
        now = SIZES.get(self.movie.size) or tuple(map(int, re.findall(r"\d+", self.movie.size)[-2:]))
        large, tall = max(now) >= 1920, now[0] < now[1]
        if one.value in ("tall", "wide") and max(now)*9 == min(now)*16 and tall == (one.value == "tall"):
            self.told.append("画面は、もうその向きです。")
            return
        want = {"tall": (1080, 1920) if large else (720, 1280), "wide": (1920, 1080) if large else (1280, 720), "square": (1080, 1080),
                "full": (1080, 1920) if tall else (1920, 1080), "hd": (720, 1280) if tall else (1280, 720)}.get(one.value, one.value)
        name = next((name for name, size in SIZES.items() if size == want), None)
        if name is None:
            raise ValueError("その大きさには書き出せません。"+_NOTHING+"選べるのは、"+"、".join(re.sub(" +", " ", name) for name in SIZES)+"です。例: 縦長にして")
        self.movie = replace(self.movie, size=name)
        self.told.append(f"画面の大きさを、{re.sub(' +', ' ', name)} にしました。" + ("縦横の比が違う映像は、切らずに、余白を付けて収めます。余白を無くすときは「画面いっぱいにして」と送ってください。" if want[0]*now[1] != want[1]*now[0] and not self.movie.fill else ""))

    def do_adjust_to(self, one):
        if "steady" in one.value and all(self.before.clips[at].still for at in self.targets(one)):
            raise ValueError(f"写真には、手ぶれ補正はありません。{_NOTHING}")
        if "hush" in one.value and not any(self.before.clips[at].audio for at in self.targets(one)):
            raise ValueError(f"映像に音が入っていません。{_NOTHING}")
        self.change(one, lambda clip: replace(clip, **one.value))

    def do_fill(self, one):
        if one.value != self.movie.fill:
            self.told.append("動画の全体を、余白を付けずに、画面いっぱいに映すようにしました。はみ出す所は切れます。" if one.value else "映像を切らずに、余白を付けて収めるようにしました。")
        self.movie = replace(self.movie, fill=one.value)

    def do_zoom(self, one):
        def make(clip):
            if one.value == "off":
                return replace(clip, zoom=100, glide=GLIDES[0])
            way, amount = one.value
            size = round(amount) if way == "in" and amount else clip.zoom+(30 if way == "in" else -30)
            if way == "out" and (clip.zoom == 100 or amount):
                raise ValueError(f"元の映像より小さくは映せません（いまの拡大は {clip.zoom}% です）。{_NOTHING}拡大をやめるときは「拡大をやめて」と送ってください。")
            if not 100 <= size <= 300:
                raise ValueError(f"拡大は、100〜300% で指定してください（いまは {clip.zoom}% です）。{_NOTHING}例: 1.5倍に拡大して")
            return replace(clip, zoom=max(100, size))
        if one.value != "off" and one.value[0] == "out":
            before = make
            make = lambda clip: before(clip) if clip.zoom >= 130 or clip.zoom == 100 else replace(clip, zoom=100)
        self.change(one, make)

    def do_fps(self, one):
        if one.value not in RATES:
            raise ValueError(f"fps は、{'・'.join(map(str, RATES))} から選んでください。{_NOTHING}例: 30fpsにして")
        self.movie = replace(self.movie, fps=one.value)
        self.told.append(f"{one.value:g} fps にしました。")

    def do_music(self, one):
        changed = edit_music(self.movie, one.value)
        if not changed:
            raise ValueError(PICK_MUSIC)
        self.movie = changed[0]

    def do_reword(self, one):
        old, new = one.value
        found = [at for at in (self.targets(one) if one.clips else dict.fromkeys(owner for owner, _ in self.items))
                 if any(old in clip.caption for _, clip in self.group(at))]
        if not old or not found:
            raise ValueError(f"「{old}」という字幕はありません。{_NOTHING}")
        for at in found:
            self.change(Order("reword", [at+1]), lambda clip: replace(clip, caption=clip.caption.replace(old, new)))

    def do_caption(self, one):
        look = one.value
        def make(clip):
            changes = {key: value for key, value in look.items() if key != "font"}
            if "font" in look:
                told = look["font"]
                size = clip.font+told if isinstance(told, int) else round(clip.font*float(told[1:])) if told[0] == "x" else round(float(told[1:]))
                if isinstance(told, int):
                    size = max(16, min(96, size))
                    if size == clip.font:
                        raise ValueError(f"字幕の大きさは、いま {clip.font} で、これより{'大きく' if told > 0 else '小さく'}できません。{_NOTHING}")
                elif not 16 <= size <= 96:
                    raise ValueError(f"字幕の大きさは、16〜96 で指定してください（いまは {clip.font} です）。{_NOTHING}")
                changes["font"] = size
            return replace(clip, **changes)
        if "caption" in look and look["caption"]:
            self.change(one, make)
            return
        # 見た目だけの頼みは、字幕のあるクリップに掛ける。字幕が無いのに「変えました」と答えない。
        named = self.targets(one) if one.clips else None
        holders = [at for at in dict.fromkeys(owner for owner, _ in self.items)
                   if any(clip.caption.strip() for _, clip in self.group(at)) and (named is None or at in named)]
        if not holders:
            where = f"{self.names(one)}には、" if one.clips and "all" not in one.clips else ""
            raise NoCaption(f"{where}字幕が入っていません。{_NOTHING}先に、字幕「こんにちは」のように、入れる文を送ってください。")
        if not one.clips and self.chosen in holders and any(clip.caption.strip() for _, clip in self.group(self.chosen)):
            holders = [self.chosen]
        for at in holders:
            self.change(Order("caption", [at+1], one.times), lambda clip: make(clip) if clip.caption.strip() else clip)

    def result(self):
        """(動画, 選ぶクリップの場所, 行ったことの文の並び) を返す。"""
        clips = tuple(clip for _, clip in self.items)
        wanted = self.named[0] if self.named and len(self.named) == 1 else self.chosen
        row = next((i for i, (owner, _) in enumerate(self.items) if owner == wanted), min(wanted, len(clips)-1))
        return replace(self.movie, clips=clips), row, self.told


def with_fade(clip, side):
    """フェードを足す。side は "in"（始めだけ）、"out"（終わりだけ）、空（両方）。反対側にもう付いていれば、両方にする。"""
    return replace(clip, fade=True, fade_side=side if not clip.fade or clip.fade_side == side else "")


def apply(movie, row, orders):
    """頼みを全部掛けて、(動画, 選ぶクリップの場所, 行ったことの文の並び, 元の番号の並び) を返す。1 つでも掛けられなければ ValueError を出す。"""
    work = _Work(movie, row)
    for one in sorted(orders, key=lambda one: one.kind != "fill"):  # 画面の大きさの返事に、余白が付くかを書く
        work.apply(one)
    return (*work.result(), [owner for owner, _ in work.items])
