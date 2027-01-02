"""Separate Python worker for local text-to-video inference. No Qt dependency."""
from collections import Counter
from contextlib import contextmanager
from functools import lru_cache
import gc
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import unicodedata

try:
    from named_things import actions_in_english, give_back, happening_now, lend, things_in_english  # AI 用の Python では、moviemaker の中で単体のスクリプトとして動く
    from camera_words import directed
    from plain_ending import before_a_look, now
    from unseen_people import shown
except ImportError:
    from moviemaker.named_things import actions_in_english, give_back, happening_now, lend, things_in_english
    from moviemaker.camera_words import directed
    from moviemaker.plain_ending import before_a_look, now
    from moviemaker.unseen_people import shown

# モデルの配布元につながらなかったことを、このアプリに知らせる行の名前。画面には出ない
NETWORK_FAILED = "network_failed"
# 取得済みのモデルを読めなかったことを、このアプリに知らせる行の名前。画面には出ない
MODEL_BROKEN = "model_broken"
# モデルの取得を始めたこと（true）と、終えたこと（false）を、このアプリに知らせる行の名前。画面には出ない。
# 取得の間は何も伝えずに長くかかるので、これが無いと、固まった GPU と見分けられない
FETCHING = "fetching"
# 利用者には代わりの作り方だけを伝え、理由（英語の例外の文など）はアプリのログに残すための知らせ
LOGGED = "logged"
# 「きれいな絵」の進み（0〜1）と、いましている事の文。アプリが、残り時間を付けて画面に出す
FINE_PROGRESS = "fine_progress"
UNTRANSLATED = "翻訳できませんでした。英語の指示を試してください。"
BLACK = "生成した映像が黒いため停止しました。指示やシードを変更してください。"
# 超解像モデルの配布元の名前。ほかのモデルと配布元が違い、無くても作れるので、アプリが分けて覚える
SHARPEN_SOURCE = "sharpen"
TURBO = "stabilityai/sd-turbo"
# ダウンロードする版を固定する。上流の更新で中身や形式が変わり、生成が壊れるのを防ぐ。
HUB_REVISIONS = {
    TURBO: "b261bac6fd2cf515557d5d0707481eafa0485ec2",
    "Xenova/opus-mt-ja-en": "1a906cfaaf7c8f4193f67f5885c082aa6dbd9d16",
    "Helsinki-NLP/opus-mt-ja-en": "0770961a39ba6bd66305b149c3f4110bcafca2e6",
    "Wan-AI/Wan2.1-T2V-1.3B-Diffusers": "0fad780a534b6463e45facd96134c9f345acfa5b",
    "Wan-AI/Wan2.1-VACE-1.3B-diffusers": "ec4d2cb062b548996b179d493fdd05340de702a1",
}
WAN = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"


def stage(name, detail):
    print(json.dumps([name, detail], ensure_ascii=True), flush=True)


def model_dir(repo, files, *, local_only=False, former=None):
    """repo の files がある場所。former は、前の版が取得した、同じ使い方のできる物。そろっていれば、取り直さずに使う。"""
    from huggingface_hub import snapshot_download
    pin = {"revision": HUB_REVISIONS[repo]} if repo in HUB_REVISIONS else {}
    try:
        cached = Path(snapshot_download(repo, allow_patterns=files, local_files_only=True, **pin))
        if _has(cached, files) or former and _has(cached, former):
            return cached
    except FileNotFoundError:
        pass
    if local_only:
        raise FileNotFoundError(f"Local files are incomplete: {repo}")
    stage(FETCHING, True)
    try:
        return Path(snapshot_download(repo, allow_patterns=files, **pin))
    finally:
        stage(FETCHING, False)


# 量子化なしの重みを使う。量子化版は「夕暮れ」「オーロラ」のような語を取り違え、指示と違う絵になっていた。
# 16 ビットの物は、32 ビットの物（前の版が取得した物と、同梱の物）と同じ訳になり、取得する量が半分で済む。
_TRANSLATOR_WEIGHTS = ["onnx/encoder_model_fp16.onnx", "onnx/decoder_model_fp16.onnx"]
_TRANSLATOR_FULL_WEIGHTS = ["onnx/encoder_model.onnx", "onnx/decoder_model.onnx"]
_TRANSLATOR_LEGACY_WEIGHTS = ["onnx/encoder_model_quantized.onnx", "onnx/decoder_model_quantized.onnx"]
_TRANSLATOR_VOCAB = ["source.spm", "target.spm", "vocab.json"]


def _has(folder, files):
    return all((Path(folder) / f).is_file() for f in files)


def translator_weights(folder):
    """folder にある翻訳モデルの重みのうち、使う物。そろった物が無ければ None。"""
    return next((files for files in (_TRANSLATOR_WEIGHTS, _TRANSLATOR_FULL_WEIGHTS, _TRANSLATOR_LEGACY_WEIGHTS)
                 if _has(folder, files)), None)


def translator_assets():
    local_only = any(os.environ.get(k) == "1" for k in
                     ("MOVIEMAKER_TRANSLATOR_LOCAL_ONLY", "MOVIEMAKER_WAN_LOCAL_ONLY"))
    folder = os.environ.get("MOVIEMAKER_TRANSLATOR")
    try:
        if folder:
            weights = vocab_dir = Path(folder)
            # 以前の版で取得した量子化版だけのフォルダーも、そのまま使えるようにする。
            if local_only and not (_has(weights, _TRANSLATOR_VOCAB) and translator_weights(weights)):
                raise FileNotFoundError(folder)
        else:
            weights = model_dir("Xenova/opus-mt-ja-en", _TRANSLATOR_WEIGHTS,
                                local_only=local_only, former=_TRANSLATOR_FULL_WEIGHTS)
            vocab_dir = model_dir("Helsinki-NLP/opus-mt-ja-en", _TRANSLATOR_VOCAB,
                                  local_only=local_only)
    except FileNotFoundError as exc:
        if local_only:
            raise ValueError("日本語の翻訳モデルが見つかりません。"
                             "モデル一覧で翻訳モデルを取得するか、英語で指示してください。") from exc
        raise
    return weights, vocab_dir


_JAPANESE = re.compile(r"[ぁ-ヿ一-鿿]")
# 設定の語（秒数、fps、画面の比）。「4秒の動画で」「60fps」「16:9」は絵の内容ではないので、英訳に混ぜない。
# 指示の文の切り分けは、ここから translation_units までの 1 か所で決める。チャットの秒数（chat_video）も
# AI 作画のカメラ（camera）も同じ決まりを使う。別々に読むと、長さとして使った秒数が、絵の内容としても訳に残る。
# 「約」は「予約」などの語の終わりでもあるので、漢字の後ろでは設定の語に含めない。
# 後ろの語（ほど、の動画、で）は、同じ字に 2 通りの当たり方ができない形で書く。
# 2 通りあると、閉じていない括弧のあとに設定の語が並ぶ入力で、括弧の式が 2 の n 乗通りを試して終わらない。
# 「です」の「で」は後ろの語に含めない（4秒です は、設定の語と文の終わりの語）。
_ABOUT = r"くらい|ぐらい|ほど|程度|前後|位|以内|以下|ちょうど|ぴったり|きっかり|ジャスト|以上(?!\s+[一-鿿])|だけ|のみ"
_OF_VIDEO = "(?:の(?:映像|動画|長さ|尺|ループ(?:動画|映像|再生)?|ムービー|クリップ|(?:ショート|短い)動画)|動画|映像|ループ)"
_NUMBER = r"\d+(?:[.．]\d+)?"
_KANJI_NUMBER = "[一二三四五六七八九十百]{1,5}"
# 長さ。「1分30秒」は 1 つの長さとして読む。漢字の「N分」は、五分咲きや十分のような別の語が多いので、「間」か秒が続く物だけを読む。
# 「5s」は、英字の続き（iPhone 5s）では製品の名前、「80s」では年代なので読まない。
_LENGTH = (rf"(?:(?:\d+\s*[〜~～\-－]\s*)?(?:\d+(?:[.．]\d+)?\s*分(?:間(?!隔)|半|\s*(?:\d+|{_KANJI_NUMBER})\s*秒(?:間(?!隔))?)?|{_NUMBER}\s*秒(?:間(?!隔)|半)?)"
           rf"|(?:{_KANJI_NUMBER}[〜~～])?{_KANJI_NUMBER}(?:秒(?:間(?!隔))?|分(?:間(?!隔)|半|{_KANJI_NUMBER}秒(?:間(?!隔))?))"
           rf"|{_NUMBER}[ \-]?(?:seconds?|secs?|minutes?|mins?)(?![A-Za-z])(?: (?:long|video|clip|movie)(?![A-Za-z]))*"
           rf"|(?<![A-Za-z] )(?<![A-Za-z])(?![5-9]0s){_NUMBER}s(?! ?[A-Za-z]))")
_RATE = rf"(?:{_NUMBER}\s*(?:fps(?![A-Za-z])|フレーム|コマ毎秒)|fps ?[:：=] ?\d+(?!\d|\s*秒))"
# 画面の比。よく使う比だけを読む。時刻（7:30）や割合（1:9）は、ここに無いので内容として残る。
_FULL_DIGITS = str.maketrans({str(n): f"[{n}{chr(0xFF10 + n)}]" for n in range(10)})  # 全角で書いた比（１６：９）も読む
_WIDE_RATIO = r"(?:16|21) ?[:：対] ?9|(?:2[.．]39|2[.．]35|1[.．]85) ?[:：] ?1".translate(_FULL_DIGITS)
_RATIO = (r"(?:(?:横長|縦長|横|縦|ワイド|正方形)の?\s?)?(?:" + _WIDE_RATIO + "|"
          + r"9 ?[:：対] ?16|4 ?[:：] ?(?:3|5)|3 ?[:：] ?(?:2|4)|2 ?[:：] ?3|5 ?[:：] ?4|1 ?[:：] ?1".translate(_FULL_DIGITS)
          + r")(?![\d:：])(?:の?(?:アスペクト比|縦横比|画面比|比率|画角|サイズ|横長|縦長))?")
_SETTING = (rf"(?:(?:(?<![一-鿿])約|およそ)\s*)?(?:{_LENGTH}|{_RATE}|{_RATIO})"
            rf"(?:(?:(?:{_ABOUT})(?:{_OF_VIDEO})?|{_OF_VIDEO})(?:で(?!す)|くらい|ほど)?|で(?!す))?")
# つなぎの語をはさんで並ぶ設定の語（3秒から5秒、5秒×60fps、60fpsの4秒の動画）は、1 つの設定の語として扱う。
_SETTINGS = rf"{_SETTING}(?:(?:から|かつ|か|と|の|[×x@＠]){_SETTING})*"
# 「12時5秒」のように、別の数の続きになっている数は、設定の語として読まない。
_SETTING_WORDS = re.compile(rf"(?<![\d.．,，時分数何一二三四五六七八九十百])(?<!\d[:：]){_SETTINGS}", re.IGNORECASE)
_GAPS = "・:：/／"  # 空白のほかに、1 句の中で語と語を分ける字
_VIDEO_OF = re.compile(rf"{_OF_VIDEO}で$")
_MAKES_VIDEO = re.compile("動画|映像|ムービー|クリップ|ループ")
# 括弧の中が設定の語と頼む言い方だけのとき（猫が歩く【4秒】、（最大6秒でお願いします））は、括弧ごと外す。
_BRACKETS = re.compile(r"[(（\[［【〔]([^()（）\[\]［］【】〔〕]{1,60})[)）\]］】〕]")
_RATIO_WORD = re.compile(_RATIO)
# 得点、時刻、混ぜる割合にはまず書かない、画面の比だと言い切れる形（16:9、縦長 9:16、4:3のアスペクト比）。
_CLEAR_RATIO = re.compile(rf"[横縦ワ正]|{_WIDE_RATIO}|.*(?:アスペクト比|縦横比|画面比|画角|サイズ|横長|縦長)")
# 比と同じ字で、試合の得点、時刻、混ぜる割合を書いた文。数字は絵の内容なので残す。
_NOT_RATIO = re.compile("試合|スコア|得点|点差|同点|時計|時刻|午前|午後|掲示板|割合|混ぜ|[勝負戦]")
_STARTS_WITH_PARTICLE = re.compile("[のをがはにもとやへ]")
# 空白をはさんでも、前の数と 1 つの語になる続き（30分 の看板、5秒 ごとに、10 seconds のカウントダウン）。
_BOUND = re.compile("を|の(?=[^ぁ-ん])(?!動画|映像|ムービー|クリップ)|[にはがもとへ](?=[^ぁ-ん])|ごと|毎(?![日朝晩週月年])|おき(?=[にの])|間隔|後(?=[にの])|以|で(?:き|出)")
# 主語と述語のそろった文（猫が歩く）と、動詞の掛かる名詞（海辺を歩く少女）。このあとに区切って書いた数は、絵の内容に掛からない。
_SENTENCE = re.compile("[がはも].*[うくぐすつぬぶむる]$")
_PICTURED = re.compile("[うくぐすつぬぶむるた][一-鿿々ァ-ヶー]{1,12}$")
_NEW_PHRASE = re.compile("(?:[一-鿿]+し?い)?[一-鿿々ァ-ヶーA-Za-z ]+[がをにのは]")  # 「2:3で敗れた少年が」の「敗れた」のような、比を受ける動詞で始まらない文
_OTHER_LENGTH = re.compile("(?<!動画の)(?<!映像の)(?:長さ|尺)[をは]$")  # 曲の長さは、髪の長さを
_LINKED = re.compile("(?:[はがをにのともへで]|まで|から|より)$")  # 続く数を受ける助詞
_CLOCKED = re.compile("起き|目覚|出発|発車|到着|着く|出る|始ま|待ち合わせ|[朝昼夜晩]$|夕方$|時$")  # 9:16 が時刻とも読める前の語
_SCENE_NOUN = re.compile("[のいな][一-鿿々ァ-ヶー]{1,12}$")  # 様子を添えた名詞（夕焼けの海、白い子猫）
_BARE_NOUN = re.compile("[^はがをにへでも、。]*[一-鿿々ァ-ヶー]$")
# 9:16 と並ぶと、時刻と読める名詞。様子の無い名詞だけの句で使う（海辺を走る電車 9:16 は、画面の比）。
_TIMED_NOUN = re.compile("電車|列車|新幹線|バス|始発|終電|終バス|[発着便]|アラーム|駅")
# 4:3 や 1:1 と並ぶと、得点か、混ぜる割合と読める語。
_COUNTED = re.compile("代表|チーム|[組軍班]|選手|対決|対抗|対戦|結果|前半|後半|ハーフ|延長|男女|配合|分量|濃度|縮尺|模型|レシピ|ソース|タレ|つゆ|酢|酒|[一-鿿ァ-ヶー]と[^ ]")
# 分と並ぶと、作る・待つ・動くのに掛かる時間と読める語（カップ麺を3分で、砂時計（3分））。
_TIMED_WORK = re.compile("麺|うどん|そば|ラーメン|パスタ|卵|茹|煮|蒸|炊|湯|(?<![夕朝日])焼|料理|弁当|[飯食茶]|コーヒー|スープ|鍋|レンジ|オーブン|時計|タイマー|時間"
                         "|徒歩|休|授業|試[合験]|前半|後半|延長|残り|待|宿題|仕事|準備|支度|掃除|運動|体操"
                         "|散歩|昼寝|睡眠|風呂|入浴|通学|通勤|移動|距離|読書|練習|勉強|瞑想|ヨガ|ランニング|マラソン|から|まで")
_ONLY_LENGTH = re.compile(rf"{_LENGTH}(?:{_ABOUT})?で?", re.IGNORECASE)
# 英語の長さに空白だけで続く、画風の語（5 seconds cinematic）。長さと 1 つの語になる物（5 seconds timer、30 seconds to Mars）は除く。
_ENGLISH_STYLE = re.compile(r"(?!(?:to|of|in|on|at|from|per|for|into|and|or|timer|countdown|rule|walk|drive|ride|run|break|delay|gap|interval|clock|challenge|warning|penalty"
                            r"|left|remaining|then|later|before|after|until|ago|more)(?![A-Za-z]))(?:[A-Za-z]|[248]k\b)[ -~]*", re.IGNORECASE)
_SINGULAR = re.compile(r"(?:second|minute|min)$", re.IGNORECASE)  # 5 second rule のように、次の語に掛かる形
_ENGLISH_LENGTH = re.compile(rf"{_NUMBER}[ \-]?(?:s|sec|min)[a-z]*", re.IGNORECASE)
_TITLE_LENGTH = re.compile(r"\d[ \-]?[SM][a-z]")  # 60 Seconds のように、頭を大きく書いた名前
# 指示の頭の「4秒で猫が歩く」「5秒赤い傘の少女が…」。主語のある文が続く秒数は、動画の長さとして書かれている。
# 主語の前に動詞があれば（10秒待つと猫が来る、3秒静止した猫が歩く）、秒数はその動詞に掛かるので残す。
_WHOLE_SCENE = re.compile("(?:[^がはうくぐすつぬぶむるただてで]{1,30})[がは].*(?:[ぁ-ん]|動画|映像)$")
# 数のすぐあとに名詞が続くと、1 つの語になる（10秒タイマー、30秒チャージ）。様子の語（赤い、白い）で始まる文だけを、別の句と読む。
_DESCRIBED = re.compile("[一-鿿]{1,3}[いな]")
_NAMED_SCENE = re.compile("[一-鿿々ァ-ヶーA-Za-z]+(?:の[一-鿿々ァ-ヶーA-Za-z]+)+$")
_AFTER_NUMBER = re.compile("[後前以目毎遅早経位台半差弱強長短速]")  # 「3秒後」「5秒前」のように、数と 1 つの語になる字
# 「5秒で桜が散る」「3秒で風船が割れる」の秒数は、動きの速さなので残す。変わり終わる動詞は数え切れないので、
# 外すのは、終わりの無い動作（歩く、笑う、浮かぶ、〜している）で文が終わるときだけにする。
_LASTING = re.compile("(?:(?:歩|泳|泣|輝|働|吹|鳴|なび|囁)[いくき]|(?:走|踊|眠|座|降|光|散歩す)[るりっ]|(?:笑|漂|舞|歌)[うい]|(?:遊|浮か|浮)[ぶび]"
                      "|(?:微笑|ほほえ|たたず|佇)[むみ]|(?:揺れ|流れ|眺め|見つめ|寝|たなび)る|[てで]い(?:る|ます)|待つ|立つ)(?:ます)?$")
_VIDEO_ASKED = re.compile("(?:動画|映像|ムービー)(?:$|[をがに](?:作|つく|見|生成|作成|して|お願い|おねがい|くだ|下さ|ほし|欲し))")  # 15秒で犬が走る動画を作って
_TO_THE_END = re.compile("まで|きる$|切る$|\\d+ ?(?:m|km|メートル|キロ|周|歩|段|回)", re.IGNORECASE)  # 着く所や量のある動作は、速さと読む
# この語に続く秒数・コマ数は、絵の内容として残す（残り10秒のカウントダウン）。
_QUANTITY_WORDS = ("残り", "のこり", "あと", "最初の", "最後の", "ラスト", "毎秒")
# 設定の語の見出しの語（長さは5秒、尺 5秒）と、その前に残る横線（猫が歩く - 5秒）。設定の語と一緒に外す。
_LABELS = (*(noun + mark for noun in ("動画の長さ", "長さ", "尺", "秒数", "再生時間", "動画の時間", "フレームレート", "アスペクト比", "縦横比",
                                      "画面比", "画面の比", "比率", "画角", "画面サイズ") for mark in ("は", "を", "")), "時間は", "画面は", "サイズは", "時間",
           *(word + mark for word in ("最大", "最長", "最低", "最短", "合計", "全体", "全部", "トータル") for mark in ("で", "")),
           "だいたい", "大体", "おおよそ", "for", "about")
_DASHES = "-－–—―"
# 設定の語に続いて句を終える言い方。
# asking: 頼むだけの言い方（4秒でお願いします、5秒がいいです）。設定の語ごと外す。訳に入ると、秒数が絵の内容として動画モデルに伝わる。
# stating: 言い切り（4秒です、4秒で大丈夫）。区切られた設定の語か、見出しの語に続くときだけ外す（記録は9秒です は絵の内容）。
# making・adjusting: 作る・設定する言い方（4秒で作って、4秒にして）。動画そのものを作る・設定するときだけ、設定の語ごと外す。
# 主語や目的語を受けるとき（シェフがパスタを60秒で作って、タイマーを3秒に設定して）は、情景の動詞なので残す。
# 後ろに続く語（ください、くれますか…）は、どの並びも 1 通りにしか区切れない語だけにする。
# 2 通りに区切れる語を足すと、当たらない長い入力で、試す数が倍々に増える。
_TAIL = re.compile("(?:(?P<asking>[をでに]?(?:お願い|おねがい|頼む|頼みます|頼んだ|たのむ|たのみます)|で?よろしく|を?(?:ください|下さい)"
                   "|で?(?:頼みたい|たのみたい)|で?いい感じ[にで]|[がで]?(?:いい|良い|よい)|を?希望|[がで]?(?:ほしい|欲しい)"
                   "|で?どうぞ|で?(?:でき|出来|いけ)(?:る|ます|ない))"
                   "|(?P<stating>です|で?(?:[Oo][Kk]|オーケー|大丈夫|十分|構いません|かまいません|いこう))"
                   "|(?P<making>[をで]?(?:(?:動画|映像|ムービー)に(?:して|まとめて)|まとめて|見せて|作って|つくって|作成して|生成して|仕上げて|出力して|作成|生成))"
                   "|(?P<adjusting>に(?:して|する|設定して|変更して|変えて|しといて|しておいて)))"
                   "(?:お願い|おねがい|ください|下さい|します|しまーす|か|いたします|致します|できますでしょうか|できますか|したい|ほしい|欲しい"
                   "|です|ね|よ|な|くれますか|くれる|くれ|もらえますか|もらえる|みて)*")
# 主語を受けると、その主語についての言い切りになる語（体力は 10秒で十分、記録は 9秒で良い）。数字は絵の内容なので残す。
_JUDGING = re.compile("[がで]?(?:でき|出来|いけ|良い|よい|[Oo][Kk]|オーケー|大丈夫|十分|構いません|かまいません)")
# 人が人に物を頼んだ場面の言い方（少年が友達に宿題を5秒で頼んだ）。動作の主と目的語があるときは、情景の動詞として残す。
_REQUESTED = re.compile("[をでに]?頼んだ")
# 設定の語を引用する言い方（5sec と書かれた看板）。数字は絵の中の文字なので残す。
_QUOTING = ("と書", "という", "と表示", "の文字")
# 主語と述語の間にあると、動作の長さと読める言い方（猫が 3秒の長さで鳴く）。
_LENGTH_OF = ("の長さで", "の尺で")
_SUBJECT_MARKS = ("は", "が")
_ARGUMENT_MARKS = ("を", "が", "は", "も")  # 主語や目的語の終わりの字
# この語を受ける「N秒で作って」「N秒にして」は、動画そのものを作る・設定する言い方。
_VIDEO_WORDS = (*(noun + mark for noun in ("動画", "映像", "ムービー", "アニメ", "長さ", "尺") for mark in "をは"),
                "様子を", "ところを", "シーンを", "場面を", "のを")
# 空白か読点をはさんで「N秒で作って」に続く語が、情景の動詞の目的語と読める形。動作の主か手段がある（シェフがパスタを、粘土で犬を）。
# 目的語だけの物（桜の花びらを 4秒で作って）は、チャットが長さを受け取る書き方なので、動画を作る頼み方として読む。
_ACTED_OBJECT = re.compile(r"[がはで].*[をがはも]$")
# 句の区切り。数字の間の . , ．（1.5倍）と、英字と「空白＋英字」の間の半角の . ,（Mt. Fuji）では区切らない。
# 頭文字の並び（U.S.）でも区切らない。「猫が歩く, cinematic」は区切る。日本語と英語を 1 句で訳すと、英語の語が消えるため。
_CLAUSE_BREAK = re.compile(r"(?:[、。，;；！!？?\n]|(?!(?<=\d)[.,．]\d)(?!(?<=[A-Za-z])[.,] +[A-Za-z])(?!(?<=[A-Z])\.[A-Z]|(?<=[A-Z]\.[A-Z])\.)[.,．])+")
_CLAUSE_SPLIT = re.compile(f"({_CLAUSE_BREAK.pattern})")  # 区切りの字も取り出す形
_COMMAS = "、，,"  # 文の途中の区切り。これだけで区切られた句は、同じ文の続き


# 訳し分けが決まっている短い語。翻訳モデルは 1 語だけの句を取り違えやすい。
_GLOSSARY = {"夕暮れ": "at dusk", "夕方": "in the evening", "夜明け": "at dawn", "朝": "in the morning", "夜": "at night",
             "アニメ調": "anime style", "アニメ風": "anime style", "実写": "photorealistic", "実写風": "photorealistic",
             "写実的": "photorealistic", "水彩画": "watercolor painting", "水彩": "watercolor", "油絵": "oil painting",
             "サイバーパンク": "cyberpunk", "スチームパンク": "steampunk", "レトロ": "retro", "近未来": "near future",
             "映画風": "cinematic", "映画のような": "cinematic", "高画質": "high quality", "柔らかい光": "soft light",
             "逆光": "backlit", "全身": "full body", "待機モーション": "idle motion", "全身の待機モーション": "full body idle motion",
             # 短編が 1 語の単位で渡す、人物・舞台・構図の語。1 語だけで訳すと別の語になる物（空 が Empty、俯瞰 が sorry）。
             # 文の中の同じ語（魔女が箒で空を飛ぶ）は、この表を通らずに翻訳モデルが訳す。
             "先生": "teacher", "女王": "queen", "勇者": "hero", "料理人": "chef", "漁師": "fisherman", "恋人": "lovers",
             "主人公": "main character", "鯉": "koi fish", "蛍": "fireflies", "鷹": "hawk", "柴犬": "Shiba Inu dog", "子猫": "kitten",
             "空": "sky", "庭": "garden", "道": "road", "畑": "farm field", "草原": "grassland", "海辺": "seaside", "路地": "alley",
             "交差点": "intersection", "谷": "valley", "田んぼ": "rice paddy", "家": "house",
             "夕焼け": "sunset glow", "朝焼け": "morning glow", "星空": "starry sky", "三日月": "crescent moon", "黄昏": "twilight",
             "夕立": "evening shower", "秋": "autumn", "昼": "daytime",
             "箒": "broom", "提灯": "paper lantern", "机": "desk", "チャイム": "chime", "焚き火": "bonfire", "刀": "katana",
             "遠景": "distant view", "俯瞰": "overhead view", "煽り": "low angle shot", "アップ": "close-up", "クローズアップ": "close-up",
             "ロングショット": "long shot", "正面": "front view", "横からの構図": "side view", "横顔": "side profile",
             "後ろ姿": "view from behind", "引き": "wide shot", "寄り": "close shot", "手持ちカメラ": "handheld camera",
             "望遠": "telephoto", "順光": "front lighting", "接写": "macro shot", "空撮": "aerial shot", "タイムラプス": "time-lapse", "真上": "directly above",
             "斜め上": "diagonally above", "ローアングル": "low angle", "和風": "Japanese style", "洋風": "Western style",
             "映画風の光": "cinematic lighting"}
# つないだあとの単位の全体がこの語のときだけ使う、用語集の続き。句の時点で切り離すと、「冬の、富士山」の「冬の」や
# 「舞妓、踊る」の「踊る」だけが翻訳モデルに渡り、I'm sorry などの別の文になる。
_LONE_WORDS = {
    # 短編の共通の語（人物・舞台・画風）を 1 語ずつ翻訳モデルで訳し、意味が変わるか、字が崩れた語。
    "舞妓": "maiko", "巫女": "shrine maiden", "天狗": "tengu", "雪女": "yuki-onna snow woman", "座敷童": "zashiki-warashi child spirit",
    "花魁": "oiran courtesan", "錦鯉": "koi carp",
    "高校の部活": "high school club activity", "部活": "school club activity",
    # 主語の無い天気の文。そのままでは raining hard、going to rain、going to take a rainbow になる
    "雨がしとしと降る": "a light rain falls", "雨がしとしとと降る": "a light rain falls", "小雨が降る": "a light rain falls", "弱い雨が降る": "a light rain falls",
    "虹がかかる": "a rainbow appears in the sky", "虹が出る": "a rainbow appears in the sky", "空に虹がかかる": "a rainbow appears in the sky", "空に虹が出る": "a rainbow appears in the sky",
    "雪原": "snowfield", "雨の街": "rainy city", "富士山": "Mount Fuji", "銭湯": "Japanese public bathhouse",
    "縁側": "veranda of a Japanese house", "砂浜": "sandy beach", "駅のホーム": "train station platform",
    "太陽花": "sunflower", "太陽花畑": "sunflower field",  # kana_names が直した「ひまわり」
    "菜の花": "rapeseed flowers", "菜の花畑": "rapeseed flower field",
    "浮世絵": "ukiyo-e", "絵本": "picture book", "劇画": "gekiga manga", "ドット絵": "pixel art", "水墨画": "ink wash painting",
    "パステル": "pastel", "パステルカラー": "pastel color",
    "漫画": "manga", "マンガ": "manga", "少女漫画": "shoujo manga", "少年漫画": "shounen manga", "アメコミ": "American comic book", "ジブリ": "Studio Ghibli", "セル画": "cel animation",
    "版画": "woodblock print", "切り絵": "paper cutout art", "鉛筆画": "pencil drawing", "色鉛筆画": "colored pencil drawing", "クレヨン画": "crayon drawing", "パステル画": "pastel drawing",
    "影絵": "shadow puppet", "童話": "fairy tale", "おとぎ話": "fairy tale", "手描き": "hand-drawn", "手書き": "hand-drawn", "写真風": "photorealistic", "セピア": "sepia tone", "セピア色": "sepia tone",
    "ストップモーション": "stop motion animation", "クレイアニメ": "claymation", "人形アニメ": "puppet animation",
    # 雰囲気の語。幻想的は Imagination、切ない雰囲気は not cut、懐かしい雰囲気は a long time ago になる
    "幻想的": "dreamlike", "神秘的": "mysterious", "ほのぼの": "heartwarming",
    **{f"{said}雰囲気": f"{english} atmosphere" for said, english in (
        ("幻想的な", "dreamlike"), ("懐かしい", "nostalgic"), ("ノスタルジックな", "nostalgic"), ("切ない", "bittersweet"), ("ほのぼのした", "heartwarming"), ("ほのぼのとした", "heartwarming"),
        ("癒される", "relaxing"), ("癒やされる", "relaxing"), ("癒し系の", "relaxing"), ("和風の", "Japanese-style"))},
    # 登場人物を 1 語で書いた物。そのままでは ninjas や high school girls のような何人もの絵になり、店員は Hey、宇宙人は spaceman になる
    "忍者": "ninja", "サムライ": "samurai", "妖精": "fairy", "天使": "angel", "ゾンビ": "zombie", "ロボット": "robot", "宇宙人": "alien", "海賊": "pirate", "消防士": "firefighter",
    "ダンサー": "dancer", "兵士": "soldier", "店員": "shop clerk", "スーツ姿の女性": "woman in a business suit", "子供": "child", "子ども": "child", "女子高生": "high school girl",
    "女子高校生": "high school girl", "男子高生": "high school boy", "男子高校生": "high school boy", "高校生": "high school student", "中学生": "junior high school student",
    "小学生": "elementary school student", "人魚": "mermaid", "狼": "wolf", "オオカミ": "wolf", "象": "elephant", "ゾウ": "elephant", "鶴": "crane bird", "クジラ": "whale", "パンダ": "panda",
    "ペンギン": "penguin", "恐竜": "dinosaur"}

# 立ち絵や人物に頼む、短い動作の句。主語の無い短い句は、翻訳モデルが別の語（うなずく が Lice）や別の人の動作
# （手を振る が Shake your hands）にする。(言い切りの形, 「て」の形, 「ます」の前の形): 英語。主語のある文は、この表を通らない。
_MOTIONS = {
    ("うなずく", "うなずいて", "うなずき"): "nod", ("頷く", "頷いて", "頷き"): "nod",
    ("首をかしげる", "首をかしげて", "首をかしげ"): "tilt head", ("首を傾げる", "首を傾げて", "首を傾げ"): "tilt head",
    ("首を振る", "首を振って", "首を振り"): "shake head", ("首を横に振る", "首を横に振って", "首を横に振り"): "shake head",
    ("首を縦に振る", "首を縦に振って", "首を縦に振り"): "nod",
    ("手を振る", "手を振って", "手を振り"): "wave hand", ("両手を振る", "両手を振って", "両手を振り"): "wave both hands",
    ("腕を組む", "腕を組んで", "腕を組み"): "cross arms", ("手を上げる", "手を上げて", "手を上げ"): "raise hand",
    ("手を挙げる", "手を挙げて", "手を挙げ"): "raise hand",
    ("肩をすくめる", "肩をすくめて", "肩をすくめ"): "shrug", ("髪をかき上げる", "髪をかき上げて", "髪をかき上げ"): "brush hair back",
    ("微笑む", "微笑んで", "微笑み"): "smile", ("ほほえむ", "ほほえんで", "ほほえみ"): "smile", ("笑う", "笑って", "笑い"): "laugh",
    ("ウインクする", "ウインクして", "ウインクし"): "wink", ("ウィンクする", "ウィンクして", "ウィンクし"): "wink",
    ("まばたきする", "まばたきして", "まばたきし"): "blink", ("瞬きする", "瞬きして", "瞬きし"): "blink",
    ("まばたきをする", "まばたきをして", "まばたきをし"): "blink", ("瞬きをする", "瞬きをして", "瞬きをし"): "blink",
    ("目を閉じる", "目を閉じて", "目を閉じ"): "close eyes", ("目を開ける", "目を開けて", "目を開け"): "open eyes",
    ("口を開ける", "口を開けて", "口を開け"): "open mouth",
    ("お辞儀する", "お辞儀して", "お辞儀し"): "bow", ("お辞儀をする", "お辞儀をして", "お辞儀をし"): "bow",
    ("あくびする", "あくびして", "あくびし"): "yawn", ("あくびをする", "あくびをして", "あくびをし"): "yawn",
    ("深呼吸する", "深呼吸して", "深呼吸し"): "take a deep breath",
    ("深呼吸をする", "深呼吸をして", "深呼吸をし"): "take a deep breath",
    ("振り向く", "振り向いて", "振り向き"): "turn around", ("振り返る", "振り返って", "振り返り"): "turn around",
    ("こちらを見る", "こちらを見て", "こちらを見"): "look at the camera", ("右を見る", "右を見て", "右を見"): "look to the right",
    ("左を見る", "左を見て", "左を見"): "look to the left", ("上を見る", "上を見て", "上を見"): "look up",
    ("下を見る", "下を見て", "下を見"): "look down",
    ("体を揺らす", "体を揺らして", "体を揺らし"): "sway body", ("髪が揺れる", "髪が揺れて", "髪が揺れ"): "hair sways",
    ("髪がなびく", "髪がなびいて", "髪がなびき"): "hair blows in the wind",
    ("髪が風になびく", "髪が風になびいて", "髪が風になびき"): "hair blows in the wind",
}
_MANNERS = {"ゆっくり": "slowly", "ゆっくりと": "slowly", "少し": "slightly", "小さく": "slightly", "軽く": "lightly",
            "静かに": "quietly", "大きく": "widely", "優しく": "gently", "やさしく": "gently", "何度も": "repeatedly", "笑顔で": "with a smile"}
_MOTION_FORMS = {form: (english, joined) for (plain, te, masu), english in _MOTIONS.items()
                 for form, joined in ((plain, False), (te, True), *((te + end, False) for end in ("いる", "ください", "ほしい")),
                                      (masu + "ます", False), (masu + "ながら", True))}


def motion(clause):
    """句の全体が、表にある動作（続けて 3 つまで）と、その様子の語だけなら英語を返す。ほかの語があれば None。"""
    found, rest = [], clause.rstrip("。")
    while rest:
        rest = rest.lstrip("、 　")
        manner = max((m for m in _MANNERS if rest.startswith(m)), key=len, default="")
        body = rest[len(manner):].lstrip("、 　")
        form = max((f for f in _MOTION_FORMS if body.startswith(f)), key=len, default="")
        rest = body[len(form):]
        # 「て」「ながら」で終わる動作のあとにだけ、次の動作が続く。
        if not form or len(found) == 3 or rest and not _MOTION_FORMS[form][1]:
            return None
        found.append(" ".join(filter(None, (_MOTION_FORMS[form][0], _MANNERS.get(manner)))))
    return " and ".join(found) or None


# 「Studio Ghibli風の草原」。続く語が用語集にあれば、画風と分けて書く。1 句で訳すと、画風の語に引かれて場所の語が落ちる。
_STYLED_WORD = re.compile(r"(?P<style>[A-Za-z][A-Za-z0-9 '&\-]{0,40}[A-Za-z0-9])\s*(?:風|調|スタイル)の(?P<word>[^、。]+)")


# 句の全体が「油絵風」。1 字の語（夜風、秋風）は風の名前なので当てない。
_LOOK_CLAUSE = re.compile(r"(?P<x>[^、。\s]{2,20})(?:風|調)")


def clause_words(clause):
    """前後の句から切り離してよい句（用語集にある語と、「英字の画風＋用語集の語」）の英語。ほかの句は None。"""
    styled = _STYLED_WORD.fullmatch(clause)
    if styled and styled["word"] in _GLOSSARY:
        return f"{_GLOSSARY[styled['word']]}, {styled['style']} style"
    return _GLOSSARY.get(clause)


_FIXED_WORDS = {**_GLOSSARY, **_LONE_WORDS}


def fixed_words(unit):
    """決めた英語がある単位の英語。clause_words の句に、「用語集の語＋風」「用語集の語＋の」と _LONE_WORDS を加える。"""
    known = _FIXED_WORDS
    word = unit.removesuffix("の")
    fixed = clause_words(unit) or known.get(unit) or known.get(word)
    look = _LOOK_CLAUSE.fullmatch(word)
    if fixed or not look or look["x"] not in known or word.endswith(_NOT_STYLE):
        return fixed
    return f"{known[look['x']]} style"


# 秒数の付かない頼む言い方。動画を作ってほしいことを伝えるだけで、絵の内容ではない。訳に入ると please や video になる。
_POLITE = "(?:ください|下さい|ちょうだい|頂戴|(?:ほしい|欲しい)(?:の?です)?)(?:ませ)?"
# 「猫が歩く動画にして」は頼む言い方。「白黒の映像にして」「猫を主役の動画にして」は、映像の様子を言う文なので、外すと意味が変わる。
_MADE_INTO = "(?:" + "|".join(f"(?<=^{noun}に)|(?<=[うくぐすつぬぶむる]{noun}に)" for noun in ("動画", "映像", "ムービー")) + ")"
_REQUEST_TAIL = re.compile(
    rf"(?P<gap>[\s{_GAPS}]{{0,20}})(?P<words>(?:どうぞ)?(?:よろしく|宜しく)?(?:お願い|おねがい)(?:(?:いた|致)?し(?:ます|まーす|たい(?:です)?)|です)?|(?:よろしく|宜しく)(?:です)?"
    rf"|(?:お願い|おねがい)(?:でき(?:ます(?:でしょう)?か|ません(?:でしょう)?か|る)|してもいいですか)"
    rf"|(?P<making>(?:(?:作って|つくって|作成して|生成して|出力して|見せて|{_MADE_INTO}して)(?:{_POLITE}|くれ|(?:もら|貰)え(?:ますか|ませんか|る)|くれ(?:ますか|ませんか|る)|(?:いただけ|頂け)(?:ますか|ませんか))?"
    rf"|(?:作り|つくり|作成し|生成し|見)たい(?:の?です)?))|{_POLITE}|頼みます|頼む|たのむ|please)[ねよ]?$", re.IGNORECASE)
_VIDEO_NOUN = "(?:動画|映像|ムービー)"
# 「猫が歩く動画を」の「動画を」。前が動詞か「の」のときだけ外す（スマホで撮った動画、少年が動画を は、物としての動画）。
_VIDEO_OBJECT = re.compile(rf"(?:^|(?<=[うくぐすつぬぶむる])|(?<=[^、。])(?<![こそあど])の){_VIDEO_NOUN}[をがは]?$|(?<=[うくぐすつぬぶむる])(?:様子|ところ|シーン|場面|の)[をが]$")
_SHOWN_NOUN = re.compile(rf"(?:(?:^|[うくぐすつぬぶむるの]){_VIDEO_NOUN}|(?:様子|ところ|シーン|場面|の))[をがに]?$")
_ANIME_OBJECT = re.compile("(?:^|(?<=[うくぐすつぬぶむる])|(?<=の)(?<![秒分半間]の))(?:アニメ|アニメーション)[をが]$")  # 「アニメ」は画風なので、頼む言い方だけを外す
# 映像を目的語や主語に取る動詞。その語が文に無ければ、続く「映像」「動画」が、絵の中の物になる（少女が撮る動画、壁に映る映像）。
_ACTS_ON_VIDEO = re.compile(rf"(?:(?P<object>(?:撮|見|観|眺め|作|送|編集|投稿|配信|再生|録画|選|楽し|探|消|保存|公開|紹介)(?!え|せ|[ぁ-ん]?れ))|(?P<subject>映|写|流れ|残|届))[ぁ-ん]{{0,5}}{_VIDEO_NOUN}[をがはに]?$")

# 作る動画の中の動作と読める、見る言い方。「子供が見る動画」「家族で楽しむ動画」は、見せる相手とも読めるので含めない。
_GAZING = re.compile(f"(?:見つめ(?:る|て)|眺め(?:る|て)|見て|観て|(?:て|んで)楽し(?:む|んで))(?:い?る)?{_VIDEO_NOUN}[をがはに]?$")


def _video_in_picture(clause, making=False):
    """句の終わりの「動画」「映像」が、作ってほしい動画ではなく、絵の中に出てくる物か。making は、「作って」が続くか。"""
    match = _ACTS_ON_VIDEO.search(clause)
    if not match or making and _GAZING.search(clause):
        return False
    return not re.search("を" if match["object"] else "[がはも]|の$", clause[:match.start()])


# 頼む言い方が受ける、撮り方と様子の終わり（カメラは固定でお願いします、猫が歩く感じでお願いします）。
_WAY_OF = re.compile("(?:感じ|雰囲気|イメージ|固定|静止|なし|無し|風|調)で$|ように$|^カメラ.*(?:て|ずに)$")


def without_request(clause, before="", last=True):
    """句の終わりから、動画を作ってほしいと頼むだけの言い方を外す。

    before は読点だけをはさんだ前の句、last は、文がこの句で終わるか。人に頼む場面（少女が友達にお願いします）、
    情景の動詞（ケーキを作って）、文の途中の「動画を作って、投稿する」は残す。
    """
    match = _REQUEST_TAIL.search(clause)
    if match:
        head, making = clause[:match.start()], match["making"]
        asked = not making or last or not clause.endswith("て")
        if not head:
            if asked and not before.endswith(("に", "を", "が", "は", "と")):
                return ""
        elif _video_in_picture(head, bool(making) and not making.startswith(("見", "し"))):
            return re.sub("[をが]$", "", head) if asked else clause
        elif making and asked and _ANIME_OBJECT.search(head):
            return head[:-1]
        elif _SHOWN_NOUN.search(head) and asked:
            return _VIDEO_OBJECT.sub("", head.removesuffix("に"))
        elif match["gap"] and asked and not head.endswith(("に", "が", "は", "と", "を", "で", "も")):
            return head
        elif re.search("お願い|おねがい|よろしく|宜しく", match["words"]) and (
                _WAY_OF.search(head) or head.endswith("で") and not re.search("[がはを]", head)):
            head = head.removesuffix("で")
            return "" if re.fullmatch(_VIDEO_NOUN, head) else head
        elif asked and head.endswith("を") and re.match("お願い|おねがい|見せて", match["words"]) and not re.search("[がはに]", head):
            return head[:-1]  # 「雨の街をお願いします」
        elif head.endswith(("て", "で")) and re.fullmatch(_POLITE, match["words"]) and (match["words"][0] in "く下" or "に" not in head):
            return head  # 「猫を歩かせてください」。動詞は残す
        elif making and re.search(r"[をに]$", head) and (polite := re.search(rf"{_POLITE}$", clause)):
            return clause[:polite.start()]  # 「ケーキを作ってください」の「作って」は情景の動詞
    return _VIDEO_OBJECT.sub("", clause) if last and re.search("[をは]$", clause) and not _video_in_picture(clause) else clause


def split_clauses(text):
    """指示を句読点で区切る。長い 1 文のまま訳すと、翻訳モデルが文の全体を取り違えるため。"""
    return [part.strip() for part in _CLAUSE_BREAK.split(text) if part.strip()]


def strip_settings(clause, before="", first=False, removed=None, around=("", ""), beside=(), bracketed=False):
    """句から設定の語を外す。before は、読点だけをはさんだ前の句（無ければ空）。

    first は、指示のいちばん初めの句か。removed に一覧を渡すと、外した設定の語を足す。
    around は、区切りの字によらない前後の句。「N分」や比が、絵の内容に掛かるかを見分けるために使う。
    beside は、同じ括弧の中か、隣の句に書かれた物。比と並ぶ長さ（桜並木、4:3、5秒）を見る。bracketed は、括弧の中か。
    迷う物は残す。残しても数が訳に混じるだけだが、外すと、頼んだ内容が消えるか、頼んでいない長さと読む。

    外すのは、句の端か、空白などで区切られた所にある設定の語（猫が歩く 4秒、4秒 猫が歩く、猫が歩く4秒）。
    後ろに語が直に続くもの（10秒数える子供）と、数量を受ける語に続くもの（残り10秒、発射まで10秒）は、絵の内容なので残す。
    「4秒の動画で猫が歩く」は、後ろに語が続いても設定と読める。
    後ろが頼む言い方だけのもの（4秒でお願いします）は、頼む言い方ごと外す。
    見出しの語（長さは5秒）は、設定の語と一緒に外す。
    """
    def gap(char):
        return char.isspace() or char in _GAPS

    def before_gaps(at):
        while at > done and gap(clause[at - 1]):
            at -= 1
        return at

    def before_label(at):
        # 「髪の長さ 4秒」の「長さ」のように、ほかの語の一部になっている物は、見出しの語として読まない。
        while clause.endswith(_LABELS, done, at):  # 「長さは最大6秒」のように、見出しの語が並ぶこともある
            for label in _LABELS:
                head = at - len(label)
                if head >= done and clause.endswith(label, head, at) and (
                        head == done or gap(clause[head - 1]) or clause.endswith(_VIDEO_WORDS + _LABELS, done, head)):
                    at = head
                    break
            else:
                break
            if not clause.endswith(_LABELS, done, at):
                spaced = before_gaps(at)
                if not clause.endswith(_LABELS, done, spaced):
                    break
                at = spaced
        return at

    def leads(at, word):
        """指示の頭の設定の語のあとの at から、動画の全体を書いた文が続くか。"""
        rest = clause[at:]
        if not first or not rest or _STARTS_WITH_PARTICLE.match(rest) or _TAIL.match(rest):
            return False
        if not word.endswith("で") and _AFTER_NUMBER.match(rest):
            return False
        if not word.endswith("で") and not gap(clause[at - 1]):
            return bool(_DESCRIBED.match(rest) and _WHOLE_SCENE.match(rest))
        return (bool(_WHOLE_SCENE.match(rest)) and (bool(_LASTING.search(rest)) and not _TO_THE_END.search(rest) or bool(_VIDEO_OF.search(word) or _VIDEO_ASKED.search(rest)))
                or word.endswith("で") and bool(_NAMED_SCENE.match(rest)))

    def sure(word, ratio, left, end, right, kind, beside):
        """内容の数とも読める設定の語（分、英語の長さ、得点や時刻と同じ字の比）が、設定だと言い切れる所にあるか。"""
        minutes = not ratio and _MINUTES_WORD.search(word)
        english = not ratio and _ENGLISH_LENGTH.match(word)
        if not (minutes or english or ratio) or ratio and _CLEAR_RATIO.match(word):
            return True
        labelled = before_label(left)
        if _MAKES_VIDEO.search(word) or re.search("video|clip|movie", word, re.IGNORECASE):
            return True
        if labelled < left:
            return not english or right == size or bool(kind) or following is not None and following.start() == right
        head = " ".join(part for part in (*kept, clause[done:left]) if part)
        own = not head  # 前後と分けて書いた設定の語
        head, rest = (head or around[0])[-200:].rstrip(), (clause[right:] or ("" if head or around[0] else around[1]))[:200].rstrip()
        if minutes and _CLOCK_HOUR.search(head):
            return False
        sentence, tailed = bool(_SENTENCE.search(head)), bool(kind)
        nine = ratio and ratio[0].translate(_ASCII_DIGITS).startswith("9")

        def framed(scene):
            """様子を添えた名詞か、長さと並ぶ比か。得点と混ぜる割合に読める語があれば、比と読まない。"""
            return not _COUNTED.search(scene) and (bool(_SCENE_NOUN.search(scene)) or any(_ONLY_LENGTH.fullmatch(part.strip()) for part in beside))
        if following is not None and following.start() == right:
            rest = ""
        if head:
            comma = english and set(clause[end:right]) & set(",.")  # 「猫が歩く, 5 seconds, cinematic」
            styled = (english and right > end and _ENGLISH_STYLE.fullmatch(rest) and not _SINGULAR.search(word)
                      and _JAPANESE.search(head) and not set(clause[end:right]) & set(_GAPS))
            if rest and not tailed and not comma and not styled and not (sentence and not own and right > end and not (english and rest[0].isascii())):
                return False
            if head.endswith(_VIDEO_WORDS) and not _OTHER_LENGTH.search(head):
                return True
            if ratio:
                if nine and _CLOCKED.search(head):
                    return tailed and not _LINKED.search(head)
                return (sentence or bool(_PICTURED.search(head)) or not _LINKED.search(head)
                        and (tailed or framed(head) or nine and ("の" in head or not _TIMED_NOUN.search(head))))
            if minutes:
                # 「夕焼けの海を1分で」「夕焼けの海（1分）」。名詞のあとの「1分」だけの物は、掛かる時間とも読めるので残す
                stated = bracketed or tailed or re.search(rf"(?:で|{_ABOUT})$", word)
                return (sentence or tailed and not _LINKED.search(head) and kind != "judging"
                        or bool(stated and kind != "judging" and re.search("[一-鿿々ァ-ヶー]を?$", head) and not _TIMED_WORK.search(head)))
            return sentence or not _LINKED.search(head) and not _TITLE_LENGTH.search(word)
        if not rest or tailed:
            return kind != "judging"
        if minutes and "間" in word or english and _TITLE_LENGTH.search(word):
            return False  # 「3分間、湯気が立つ」は、動作の長さ
        if english and rest[0].isascii() and rest[0].isalpha() and not set(clause[end:right]) & set(",."):
            return False  # 30 second timer が鳴る
        if ratio and word.endswith("で"):
            return right == size or bool(_NEW_PHRASE.match(rest) and (_SENTENCE.search(rest) or _PICTURED.search(rest)))
        if english and not minutes and right > end and _SCENE_NOUN.search(re.sub(" [ -~]+$", "", rest)):
            return not _SINGULAR.search(word)  # 5 seconds 夕焼けの海
        if ratio and (framed(rest) or nine and _BARE_NOUN.match(rest)) and not (nine and (_TIMED_NOUN.search(rest) or _CLOCKED.search(rest))):
            return True  # 「9:16、夕焼けの海」
        return bool(_SENTENCE.search(rest) or ratio and _PICTURED.search(rest))

    kept, done, size = [], 0, len(clause)
    not_ratio, not_score = bool(_NOT_RATIO.search(clause)), not any(map(_NOT_RATIO.search, around))
    matches = list(_SETTING_WORDS.finditer(clause))
    for previous, match, following in zip((None, *matches), matches, (*matches[1:], None)):
        start, end = match.span()
        left, right = before_gaps(start), end
        while right < size and (gap(clause[right]) or clause[right] in ",." and clause[end - 1].isascii()):
            right += 1  # 英字の続く「5 seconds, cinematic」は、読点の前で句が切れない
        # 「まで」は、直に続く数だけを内容として読む。空白で区切った秒数は、チャットが長さとして受け取る書き方。
        if clause.endswith(_QUANTITY_WORDS, 0, left) or clause.endswith("まで", 0, start) or clause.startswith(_QUOTING, right):
            continue
        ratio = _RATIO_WORD.match(match.group())
        subject = clause[:left]
        ending = None if right == size else _TAIL.fullmatch(clause, right)
        if not ending and right > end and _BOUND.match(clause, right):
            continue
        if ratio and (not_ratio or not (not_score or _CLEAR_RATIO.match(match.group())) or not ending and _STARTS_WITH_PARTICLE.match(clause, right)
                      or subject.endswith(("は", "が", "に", "の", "と", "も")) and not subject.endswith(_VIDEO_WORDS) and before_label(left) == left):
            continue
        if ratio and clause.startswith("で", right) and not _TAIL.fullmatch(clause, right):
            if left:
                continue
            end = right = right + 1  # 「16:9 で猫が歩く」
        if match.group()[-1:].isascii() and re.match(r"(?:of|later|before|after|until|ago|left|remaining|then)\b", clause[right:right + 12], re.IGNORECASE):
            continue  # 「5 seconds later」「10 seconds left」
        opened = left < start or start == done or clause[start - 1] in "(（"
        kind = "" if ending is None else "judging" if _JUDGING.match(clause, right) else ending.lastgroup
        chained = following is not None and following.start() == end
        closed = right > end or end == size or clause[end] in ")）" or chained
        near = [other.group() for other in (previous if previous and all(map(gap, clause[previous.end():start])) else None,
                                            following if following and following.start() == right else None) if other]
        if not sure(match.group(), ratio, left, end, right, kind, (*beside, *near)):
            continue
        if not left and first and right == end and (asked := _TAIL.match(clause, right)) and asked.lastgroup in ("asking", "making"):
            if (rest := clause[asked.end():]) and rest[0].isspace() and not _BOUND.match(rest.lstrip()):
                # 「5秒の動画をお願いします 黒猫が窓辺で眠る」。句点の代わりに空白で区切ってある
                if removed is not None:
                    removed.append(match.group())
                done = asked.end() + len(rest) - len(rest.lstrip())
                continue
        tail = None if chained else ending
        kind = tail.lastgroup if tail else ""
        if tail and before_label(left) == left and not subject.endswith(_VIDEO_WORDS) and (
                (_JUDGING.match(clause, right) and subject.endswith(_SUBJECT_MARKS))
                or (_REQUESTED.match(clause, right) and _ACTED_OBJECT.search(subject))):
            continue
        if kind == "asking" or (kind == "stating" and (opened or before_label(left) < left)):
            closed, right = True, size
        elif kind in ("making", "adjusting") and right == end:
            word = match.group()
            head = clause[:left] if left else before  # 動詞が受ける語。句の頭の設定の語は、前の句を受ける
            if (ratio or _MAKES_VIDEO.search(word) or before_label(left) < left
                    or head.endswith(_VIDEO_WORDS) or not head.endswith(_ARGUMENT_MARKS)
                    or (opened and not _ACTED_OBJECT.search(head))):
                closed, right = True, size
            elif kind == "adjusting":
                continue  # 数字が絵の内容（タイマーを3秒に設定して）
            else:
                # 秒数だけを外し、動詞は前の語に続けて残す（シェフがパスタを作って）。
                kept.append(clause[done:left] + clause[end:])
                if removed is not None:
                    removed.append(match.group())
                done = size
                break
        if closed and right == size and not kind and subject.endswith("は") and before_label(left) == left and not subject.endswith(_VIDEO_WORDS):
            continue  # 「制限時間は5秒、走る選手」
        if not closed and right < size and match.group().endswith(_LENGTH_OF) and subject.endswith(_SUBJECT_MARKS):
            continue
        if closed or (opened and (ratio or _VIDEO_OF.search(match.group()))) or (before_gaps(before_label(left)) == 0 and leads(end, match.group())):
            if removed is not None:
                removed.append(match.group())
            left = before_gaps(before_label(left))
            if left > done and clause[left - 1] in _DASHES and (left - 1 == done or clause[left - 2].isspace()):
                left = before_gaps(left - 1)
            kept.append(clause[done:left])
            done = right
    if not done:
        return clause
    return " ".join(part for part in (*kept, clause[done:]) if part)


# 「猫が歩く 二、三秒」の「二、」は、おおよその長さの一部。読点で句が切れると、「二」だけが絵の内容に残る。
_ROUGH_SECONDS = re.compile(rf"(?:(?<=[\s、。])|^)([一二三四五六七八九])[、,，](?=[一二三四五六七八九十]秒間?(?:{_ABOUT})?で?\s*(?:[。\n]|$))")
# 「5秒くらいの、海辺を走る犬の動画」。読点をはさんで、動画の長さを先に書いた形。「3秒の、長い沈黙」は、絵の内容として残す。
_LENGTH_FIRST = re.compile(rf"^(\s*(?:(?:約|およそ)\s*)?{_LENGTH}(?:{_ABOUT})?)の(?=[、,，][^。\n]{{1,200}}の(?:動画|映像|ムービー))")
_ASCII_DIGITS = str.maketrans("０１２３４５６７８９", "0123456789")
_MINUTES_WORD = re.compile(r"[\d一二三四五六七八九十百]\s*分|\d[ \-]?min", re.IGNORECASE)
_CLOCK_HOUR = re.compile(r"[\d一二三四五六七八九十]\s*時$")


def _marked_clauses(text, keep=str.isalnum, removed=None):
    """(句, 前の句と読点だけで区切られているか) の一覧。設定の語を外し、keep に当たる字が残らない句は飛ばす。"""
    def bracket(match):
        found = []
        around = tuple(clause.strip() for clause in (_CLAUSE_BREAK.split(text[max(0, match.start() - 200):match.start()])[-1],
                                                     _CLAUSE_BREAK.split(text[match.end():match.end() + 200])[0]))
        parts = _CLAUSE_BREAK.split(match[1])
        inner = [strip_settings(piece.strip(), removed=found, around=around, beside=parts[:index] + parts[index + 1:], bracketed=True)
                 for index, piece in enumerate(parts)]
        if not found or any(keep(char) for clause in inner for char in clause):
            return match[0]
        if removed is not None:
            removed.extend(found)
        return " "

    text = _LENGTH_FIRST.sub(r"\1", _ROUGH_SECONDS.sub(r"\1〜", text))
    # 括弧の中の設定の語は、上の bracket が決めた。設定だと言い切れなかった「日本代表（2:3）」「カップ麺（3分）」は残す。
    pieces = _CLAUSE_SPLIT.split(_BRACKETS.sub(bracket, text))
    marked, comma_only = [], True
    for index, piece in enumerate(pieces[::2]):
        if index and pieces[2 * index - 1].strip(_COMMAS):
            comma_only = False  # 句点・改行など、文の終わり
        joined = comma_only and bool(marked)
        following = pieces[2 * index + 2].strip() if 2 * index + 2 < len(pieces) else ""
        clause = strip_settings(piece.strip(), marked[-1][0] if joined else "", not marked, removed, (marked[-1][0] if marked else "", following),
                                (following, pieces[2 * index - 2] if index else ""))
        if any(keep(c) for c in clause):
            marked.append((clause, joined))
            comma_only = True
    return marked


def content_clauses(text):
    """訳す句の一覧。設定の語を外し、訳すものが残らない句（設定の語だけ、絵文字だけ）は飛ばす。"""
    return [clause for clause, _ in _marked_clauses(text)]


_KANJI_DIGITS = {digit: value for value, digit in enumerate("一二三四五六七八九", 1)}


def _kanji_value(word):
    hundreds, hundred, word = word.rpartition("百")
    tens, ten, ones = word.rpartition("十")
    return (_KANJI_DIGITS.get(hundreds, 1) * 100 if hundred else 0) + (_KANJI_DIGITS.get(tens, 1) * 10 if ten else 0) + _KANJI_DIGITS.get(ones, 0)


def written_seconds(text):
    """設定の語として外す長さのうち、初めの物の秒数を返す。長さが書かれていなければ None。"""
    if not re.search(rf"\d|{_KANJI_NUMBER}", text):  # 数の無い長い文で、設定の語を探して待たせない
        return None
    removed = []
    _marked_clauses(text, removed=removed)
    for word in removed:
        if match := re.search(rf"(?<!\d){_LENGTH}", word, re.IGNORECASE):
            part = re.sub(r"^\d+\s*[〜~～\-－]\s*(?=\d)", "", match[0]).replace("．", ".")
            part = re.sub(rf"^{_KANJI_NUMBER}[〜~～]", "", part)
            part = re.sub(_KANJI_NUMBER, lambda kanji: str(_kanji_value(kanji[0])), part)
            half = "半" in part
            numbers = [float(n) for n in re.findall(r"\d+(?:\.\d+)?", part)]
            if "分" in part or "min" in part.lower():
                return numbers[0] * 60 + (numbers[1] if len(numbers) > 1 else 30 if half else 0)
            return numbers[0] + (.5 if half else 0)
    return None


def ends_with_label(text):
    """文が「長さは」「再生時間：」のような見出しの語で終わるか。続く秒数だけを切り取ると、見出しの語が絵の内容として残る。"""
    return text.rstrip(" 　:：").endswith(_LABELS)


# 絵の内容にならない絵文字。顔・手ぶり・ハート・音符・きらめき・囲み文字・ボタンや図形の記号。頼む言い方に添える飾りとして使われる。
_DECORATIVE = re.compile("[\U0001F600-\U0001F64F\U0001F910-\U0001F92F\U0001F970-\U0001F97A\U0001F9D0\U0001FAE0-\U0001FAE8"  # 顔
                         "\U0001F440-\U0001F450\U0001F4AA\U0001F590-\U0001F596\U0001F90C-\U0001F90F\U0001FAF0-\U0001FAF8"  # 手ぶり
                         "\U0001F493-\U0001F49F\U0001F5A4\U0001F9E1\U0001FA75-\U0001FA77"  # ハート
                         "\U0001F31F\U0001F3B5\U0001F3B6\U0001F4A2\U0001F4AB-\U0001F4AD\U0001F4AF"  # きらめき・音符・吹き出し
                         "\U0001F100-\U0001F1E5\U0001F200-\U0001F251\U0001F500-\U0001F524\U0001F532-\U0001F53D"
                         "\U0001F780-\U0001F7FF]")  # 囲み文字・ボタン・図形
# BMP の記号（★ ♪ © ✨ ☆ ♡ →）は飾りとして読む。物や天気の絵になっている字だけを、絵の内容として読む。
_BMP_PICTURES = frozenset("☀☁☂☃☄☔☕☘⚡⚽⚾⛄⛅⛰⛱⛲⛳⛴⛵⛺✈❄")


def _is_picture(char):
    """絵の内容になる絵文字か（🐈、🌸、⛄）。"""
    if char < "\U0001F000":
        return char in _BMP_PICTURES
    return unicodedata.category(char) == "So" and not _DECORATIVE.match(char)


def picture_clauses(text):
    """物や生き物の絵文字が残る句の一覧。訳す句が無い指示（🐈 4秒）で、絵文字をそのまま渡すために使う。

    飾りの記号や絵文字だけの句（✨、★、👍）は拾わない。拾うと、頼む言い方に添えた記号 1 つを指示にして作り始める。
    """
    return [clause for clause, _ in _marked_clauses(text, _is_picture)]


# 句の終わりが助詞・て形なら、次の句と同じ述語に掛かる（犬が、川沿いの道を、走る）。
_PARTICLE_END = re.compile(r"(?:[がをにへとはもでのてや]|から|まで|より|ながら|つつ|たり|だり|ば|たら|だら)$")
_SUBJECT = re.compile(r"[がは]")
_HIRAGANA_END = re.compile(r"[ぁ-ん]$")
# 主語のあとの、「だ」を付けずに終わる様子の語（市場はにぎやか、通りはしずか）。
_STATE_END = re.compile(r"(?:や|静|しず)か$")
_KATAKANA = re.compile(r"[ァ-ヶー]+")
_KANJI_ONLY = re.compile(r"[一-鿿々]+")
# つないで 1 つの単位にする長さの上限（字）。長い単位は、翻訳モデルが途中の句を落としたり、同じ語をくり返したりする。
_UNIT_LIMIT = 80


def joins_next(clause, following):
    """読点の前後を、1 つの単位のまま訳すか。

    読点で切って別々に訳すと、主語と述語が離れ、主語が消えたり、翻訳モデルが別の主語（I、We）を補ったりする。
    前の句が助詞・て形で終わるとき、または、後ろの句に主語（が・は）が無くひらがなで終わる
    （前の句と主語を分け合う述語）ときは、切らない。
    """
    if _PARTICLE_END.search(clause):
        return True
    return not _SUBJECT.search(following) and bool(_HIRAGANA_END.search(following))


# 「猫の顔のアップ」。そのまま訳すと、Up the cat's face のように「上へ」の意味になり、寄りの絵にならない。
# 人と動物に close-up と書くと、横長の絵では目や口だけに切れるので、顔の全体が入る head and shoulders（胸から上）にする。
# close-up が合うのは花だけで、カップや手は切れ端の絵になる。物は名前だけにする（名前だけで、画面いっぱいに描かれる）。
# ここに無い語（給料、データ、髪）は、別の意味のアップもあるので直さない。
_LIVING = ("顔", "表情", "人", "女", "男", "女性", "男性", "女の子", "男の子", "少女", "少年", "子供", "子ども", "赤ちゃん", "おじいさん",
           "おばあさん", "選手", "歌手", "兵士", "騎士", "侍", "巫女", "舞妓", "姫", "王様", "女王", "勇者", "先生", "キャラクター", "主人公",
           "猫", "犬", "鳥", "馬", "熊", "象", "虎", "ライオン", "パンダ", "狐", "狼", "うさぎ", "ウサギ", "兎", "猿", "羊", "牛", "豚", "鹿",
           "リス", "ペンギン", "フクロウ", "鷹")
_FACE_OF = re.compile(rf"(?P<x>.*(?:{'|'.join(_LIVING)}))の(?P<side>横)?顔")
_FLOWERS = ("花", "桜", "バラ", "薔薇", "チューリップ", "花びら")
_THINGS = ("葉っぱ", "の葉", "果物", "木の実", "料理", "ケーキ", "コーヒー", "コーヒーカップ",
           "ティーカップ", "マグカップ", "グラス", "時計", "指輪", "宝石", "水滴", "の手", "右手", "左手", "両手", "手元", "足元", "口元", "目元",
           "の目", "の瞳", "の指", "指先", "鼻", "ラーメン", "寿司", "リンゴ", "りんご", "車", "文字盤", "商品", "製品", "看板", "人形", "楽器", "鍵盤", "手紙", "唇", "背中")
# カタカナの物の名前（スニーカー、ハンバーガー）。「上がる」と言う語は除く
_KATAKANA_THING = ("(?<![ァ-ヶー])(?!(?:データ|レベル|スキル|スピード|ペース|テンポ|コスト|ランク|ブログ|ファイル|バージョン|テンション|イメージ|スコア|パワー|ボリューム|モチベーション|ステータス|クオリティ|ギャラ)の)"
                   "[ァ-ヶー]{3,}(?=の[どド]?アップ)")
# 「ピアノを弾く手」「閉じた目」「月」。前の字を見て、「上手」「3番目」「来月」のような別の語は除く。
_MARKED = r"(?<![^うくぐすつぬぶむるた])(?:手|目|瞳|指)|(?<![一-鿿0-9])(?:月|葉|剣|刀|靴|鍵|皿|箱|瓶|本|足|傷)"
_SHOWN = "(?:映す|写す|撮る|(?:映し|写し|撮っ)て)?"
_ASKING = "(?:(?:して|作って|見せて|映して|写して|撮って)(?:ください|下さい|ほしい|欲しい)?|する|作る|見せる|映す|写す|撮る|お願い(?:します)?)"
_CLOSE_UP = re.compile(rf"(?P<x>.*(?:{'|'.join(_LIVING + _FLOWERS + _THINGS)}|{_MARKED}|{_KATAKANA_THING}))"
                       rf"(?:の[どド]?アップ|(?<=顔)[どド]?アップ|をアップで{_SHOWN}|をアップに(?={_ASKING}|$)|がアップ(?:になる|で映る))"
                       r"(?:の?(?:ショット|シーン|カット|映像|動画|構図|画面|画|絵))?"
                       rf"(?:を?{_ASKING}|で{_ASKING}|に{_ASKING}|から始(?:まる|めて|める)|に|で)?")
# 「画面いっぱいに猫の顔のアップ」。寄りの英語を足すので要らず、残すと「画面だらけの猫」の意味に訳される。
_FILLING = re.compile("(?:画面(?:の)?(?:いっぱい|一杯|全体)(?:に|の)|画面に大きく)")


def close_up(clause):
    """句の全体が「〜のアップ」なら、(映す物, 足す英語) を返す。足さない物の英語は空。ほかの句は None。"""
    match = _CLOSE_UP.fullmatch(clause)
    if not match:
        return None
    x = _FILLING.sub("", match["x"], count=1)
    # face と書くと、寄りすぎて口が切れる。「女の子の顔」は、女の子の胸から上として頼む。
    if owner := _FACE_OF.fullmatch(x):
        return owner["x"], "side profile, head and shoulders" if owner["side"] else "head and shoulders"
    return x, "head and shoulders" if x.endswith(_LIVING) else "close-up" if x.endswith(_FLOWERS) else ""


def translation_units(text):
    """訳す単位の一覧。(原文, そのまま使う英語 または None) の組。

    用語集に当たる句と、日本語をふくまない句は、訳さずにそのまま使う。
    残りの句は、同じ述語に掛かる句を読点でつないで、1 つの単位にする（_UNIT_LIMIT 字まで）。
    つなぐ句がどれも決めた英語を持つとき（油絵風の、ひまわり畑）は、つながずに分ける。
    """
    marked = []
    cut = _marked_clauses(text)
    for (clause, joined), following in zip(cut, (*cut[1:], None)):
        if not close_up(clause):  # 「猫の顔のアップの動画を作って」は、頼む言い方までふくめて寄りの絵として読む
            clause = without_request(clause, marked[-1][0] if joined and marked else "", following is None or not following[1])
        if any(map(str.isalnum, clause)):
            marked.append((clause, joined))
    units, group = [], []

    def flush():
        if group:
            whole = all(map(fixed_words, group))
            units.extend((unit, None) for unit in (group if whole else ["、".join(group)]))
            group.clear()

    for (clause, _), following in zip(marked, (*marked[1:], None)):
        fixed = clause_words(clause) or (None if _JAPANESE.search(clause) else clause)
        if fixed:
            flush()
            units.append((clause, fixed))
            continue
        if closer := close_up(clause):
            group.append(closer[0])
            flush()
            if closer[1]:
                units.append(("アップ", closer[1]))
            continue
        group.append(clause)
        if (following is None or not following[1] or not joins_next(clause, following[0])
                or sum(map(len, group)) + len(following[0]) > _UNIT_LIMIT):
            flush()
    return units


# 日本語の文にまぜて書かれる、よくある英字の語。そのまま訳すと、cafe が safety、neon が Hanon になるので、カタカナで書いた形にそろえる。
# 名前（Tokyo Tower）や、続けて書いた英語（cinematic lighting）は、そのまま渡す
_MIXED_WORDS = {"cafe": "カフェ", "café": "カフェ", "bar": "バー", "neon": "ネオン", "bike": "バイク", "retro": "レトロ", "fantasy": "ファンタジー",
                "steampunk": "スチームパンク", "cyberpunk": "サイバーパンク", "party": "パーティー", "beach": "ビーチ", "robot": "ロボット", "city": "都会",
                "car": "車", "cat": "猫", "dog": "犬", "girl": "少女", "boy": "少年", "sf": "サイエンスフィクション",
                "sci-fi": "サイエンスフィクション", "neon city": "ネオン街", "mt. fuji": "富士山", "mt fuji": "富士山", "mount fuji": "富士山", "rpg": "ゲーム", "cm": "コマーシャル"}
_MIXED = re.compile(rf"(?<![A-Za-z0-9'&+\-/.:])(?<![A-Za-z0-9'&,.] )(?:{'|'.join(re.escape(word) for word in sorted(_MIXED_WORDS, key=len, reverse=True))})(?=\s?[ぁ-んァ-ヶ一-鿿]|$)", re.I)


def mixed_words(text):
    """「neon街を走るbike」を「ネオン街を走るバイク」にする。"""
    return re.sub(r"(?:drone|ドローン)視点の", "ドローンから見た", _MIXED.sub(lambda found: _MIXED_WORDS[found[0].lower()], text), flags=re.I)


# 英字を 1 つ以上ふくむ半角の並び（Studio Ghibli、cinematic lighting、4K、3D）。数字だけの並びは取らない。
_ASCII_RUN = re.compile(r"[A-Za-z0-9][A-Za-z0-9 '&+\-/.:]*[A-Za-z0-9]|[A-Za-z]")
_HAS_LETTER = re.compile(r"[A-Za-z]")
# 設定の書き方に見える英字の並び（60fps、fps:60、5 seconds）。訳から落ちていても、足し戻さない。
_SETTING_LIKE = re.compile(r"fps|\d\s*(?:sec|seconds?|frames?)\b", re.IGNORECASE)
# 「X風」「X調」。X は英字の並びか、2 字以上の漢字・カタカナの語（水彩画、サイバーパンク、手持ちカメラ）。
# 強風・台風・色調・体調は X が 1 字なので当たらない。X が 2 字以上で画風でない語は _NOT_STYLE で外す。
# X の長さには上限を付ける。上限が無いと、区切りの無い長い入力で、当て直す回数が字数の 2 乗になる。
# 書き直すのは「風」「調」の所だけなので、X が上限より長くても結果は変わらない。
_STYLE_SUFFIX = re.compile(r"(?P<x>[A-Za-z][A-Za-z0-9 '&\-]{0,40}[A-Za-z0-9]|[一-鿿々ァ-ヶー]{2,20})\s*(?P<s>風|調)"
                           r"(?=の|な|に|で|$|[、。，,\s])")
# 風の名前と、調子・音楽の語。前に語が付いても画風ではない（大型台風、絶好調、命令口調、ハ長調、白基調）。
# 画風の語の終わりと重なる語（画風、家風、海風、語調、曲調）は入れない。漫画風、古民家風、地中海風、物語調、歌謡曲調が書き直せなくなる。
_NOT_STYLE = ("ビル風", "季節風", "偏西風", "偏東風", "貿易風", "太陽風", "海陸風", "型台風", "大台風", "屏風", "強風", "暴風", "突風",
              "烈風", "疾風", "旋風", "潮風",
              "好調", "不調", "順調", "快調", "低調", "協調", "失調", "空調", "口調", "基調", "長調", "短調", "色調")


def style_suffix(text):
    """「X風」「X調」を「Xスタイル」に書き直す。英字の X は「X style」にする。

    そのままだと、翻訳モデルが「風」を wind と訳したり、落としたりする。
    """
    def rewrite(match):
        x = match.group("x")
        if (x + match.group("s")).endswith(_NOT_STYLE):
            return match.group(0)
        return f"{x} style" if _HAS_LETTER.search(x) else f"{x}スタイル"
    return _STYLE_SUFFIX.sub(rewrite, text)


# 画風を「絵本のような絵」「油絵っぽい」と書いた句。「絵本風」と同じ、決めた英語にする
_LIKE_LOOK = re.compile(r"(?:(?<=[、。])|^)(絵本|油絵|水彩画?|浮世絵|水墨画|版画|漫画|マンガ|劇画|ドット絵|切り絵|(?:色?鉛筆|クレヨン|パステル)画|影絵|童話|おとぎ話|手[描書]き|写真|実写|ジブリ)"
                        r"(?:の?ような|みたいな|っぽい)(?:絵柄?|画|イラスト|画風|タッチ|雰囲気|感じ|映像|動画)?で?(?=$|[、。])")


# 翻訳モデルが読めない画風の語。「切り絵風の町」を 1 つの文で訳すと sawing style、「アメコミ風のヒーロー」は fashion hero になる
_LOOK_FIRST = re.compile(r"(?:(?<=[、。])|^)(?:スタジオ・?)?(ジブリ|アメコミ|切り絵|版画|セル画|少[女年]漫画)(?:風|調|っぽい|のような|みたいな)の?(?=[^、。風調でに])([^、。]*[^、。をがはにでとへのもや])(?=$|[、。])")


def look_last(text):
    """場面の前に付いた画風（切り絵風の町）を、場面の後ろに分ける（町、切り絵風）。画風は絵の全体のことなので、意味は変わらない。"""
    return _LOOK_FIRST.sub(r"\2、\1風", _LIKE_LOOK.sub(r"\1風", text))


# 「アニメの少女」は cartoon girl になり、海外の漫画の絵になる。画風の言い方にそろえると、anime style と訳される。
# 主題歌やポスターのように、作品そのものを言う語が続くときは、画風ではないので直さない。
_ANIME_WORK = ("(?:主題歌|[曲歌話本]|音楽|ポスター|雑誌|グッズ|放送|番組|監督|制作|作者|聖地|イベント|フィギュア|コスプレ|最終回|声優|店|看板|画面|ＤＶＤ|DVD"
               "|[TＴ]シャツ|舞台|日(?![一-鿿])|原画|歴史|会社|仕事|キーホルダー|ステッカー|シール|カード)")
_ANIME_LOOK = re.compile(rf"(?<![一-鿿々ァ-ヶー])(?:テレビ)?アニメ(?:(?:の(?:ような)?|っぽい|みたいな)(?!{_ANIME_WORK})|(?=美?少女|キャラ))")
# 「アニメっぽくない」「アニメ風にしないで」「アニメより写実的」。画風を断っているので、アニメの画風を伝える書き直しも補いもしない。
# 「アニメ風の少女は笑わない」を断りと読まないように、アニメと打ち消しの間は、画風を言う語と助詞だけにする。
# 「抑える」「嫌」「違う」は、「抑えた色合い」「嫌そうな顔」のように絵の中身も言うので、断る形で区切りに来るときだけ読む。
_NO_ANIME = re.compile("[非脱]アニメ|アニメ(?!ー)(?:っぽ|ぽ|風|調|スタイル|的|みたい|らし|ちっく|よう|絵柄?|画風|感じ|雰囲気|表現|タッチ|見え|使わ|入れ|あり"
                       "|[なのにではもさくじゃをがとしてすい]){0,8}(?:な[いくし]|無[いくし]|ません|ず(?=[に、。]|$)|以外|禁止|やめ|止め|不要|いらな|いりません|より|NG|ＮＧ|ゼロ|抜き"
                       "|(?<=を)(?:抑え|控え|避け)|(?:抑え|控え|避け)て?(?=[、。 　]|$)|(?:だめ|ダメ|嫌|いや|違う)(?=[、。 　]|$|で(?:す|、)|だ|なの)|(?<=とは)違)")
_PETALS = "桜の花(?:びら)?|桜|花びら|(?<![一-鿿菜の])花|落ち葉|枯れ葉|木の葉|葉っぱ|葉|紅葉"
# 「舞う」は bloom や roll になる。花や葉が主語のときだけ、同じ動きの「落ちる」「飛ぶ」にする。蝶や舞妓の「舞う」は直さない。
_FLUTTER = re.compile(rf"(?P<x>{_PETALS})(?P<how>[がも][^、。がはを]{{0,8}}?)舞(?P<form>う|って|い(?:散|落ち|降り)(?:る|って|て)|い(?=、|$))")
_CALM_FORMS = {"う": "る", "って": "て", "い": ""}


# 動作の言い方のうち、翻訳モデルが別の動作に訳す物と、同じ動作で正しく訳される言い方。右は、本物の翻訳モデルで確かめた物。
# 「ハイハイする」は go high、「ブランコをこぐ」は goes to the swinger、「涙をぬぐう」は tear（泣く）、「手紙を破る」は breaks になる。
_WIPES = {"う": "く", "った": "いた", "って": "いて", "い": "き"}
_ACT_WORDS = tuple((re.compile(pattern), plain) for pattern, plain in (
    ("フリスビー(?!をくわえ)", "フライングディスク"),
    # 撮り方の語を句に残すと、空撮は Empty view、タイムラプスは time laps になる。離して、英語で伝える
    ("(?:ドローン(?:で|による|の))?(?P<x>[^、。\n]{1,20}?)[をの]空撮(?:する|した映像|映像|動画)?(?=$|[、。\n])", r"\g<x>、aerial view"),
    ("(?P<x>[^、。\n]{1,20})のタイムラプス(?:映像|動画)?(?=$|[、。\n])", r"\g<x>、タイムラプス"),
    ("タイムラプス(?:撮影)?[での](?P<x>[^、。\n]{2,30})(?=$|[、。\n])", r"\g<x>、タイムラプス"),
    # 「赤い傘を差す」は turns off a red umbrella になる。傘に語が付かない形は named_things が直す
    ("(?<=[いなのた]傘を)[差さ](?P<f>す|して|し(?=な|ま|、))", lambda m: "持" + {"す": "つ", "して": "って", "し": "ち"}[m["f"]]),
    ("バレリーナ", "バレエダンサー"),
    ("(?<=床を)(?:ハイハイ|はいはい)(?P<f>する|して|した|し(?=なが|ま|始|、|$))", lambda m: "這" + {"する": "う", "して": "って", "した": "った", "し": "い"}[m["f"]]),
    ("(?:ハイハイ|(?<=[がは])はいはい)を?(?P<f>する|して|した|し(?=なが|ま|始|、|$))",
     lambda m: "四つん這いで進" + {"する": "む", "して": "んで", "した": "んだ", "し": "み"}[m["f"]]),
    ("ブランコ(?:を(?:こ|漕)|に乗)(?P<f>ぐ|る|いで|って|いだ|った|ぎ|り)",
     lambda m: "ブランコで遊" + {"ぐ": "ぶ", "る": "ぶ", "いで": "んで", "って": "んで", "いだ": "んだ", "った": "んだ", "ぎ": "び", "り": "び"}[m["f"]]),
    ("(?<!目の)涙を(?:ぬぐ|拭)(?P<f>う|って|った|い(?=なが|ま|、|$))", lambda m: "目の涙を拭" + _WIPES[m["f"]]),
    ("(?P<x>手紙|紙|写真|ページ|書類|ポスター|封筒)を破(?P<f>る|って|った|り(?=なが|ま|、|$))",
     lambda m: m["x"] + "を二つに引き裂" + {"る": "く", "って": "いて", "った": "いた", "り": "き"}[m["f"]]),
    ("(?P<x>薪|まき|丸太)を割(?=る|って|った|り(?:なが|ま|、|$))", lambda m: m["x"] + "を二つに切"),
    ("(?P<x>剣|刀|斧)を振り下ろ(?P<f>す|して|した|し(?=なが|ま|、|$))",
     lambda m: m["x"] + "を下へ振" + {"す": "る", "して": "って", "した": "った", "し": "り"}[m["f"]]),
    ("(?<=[剣刀]を抜いて)構え", "身構え"),
    ("髪を(?:とか|梳か|梳)(?P<f>す|して|した|し(?=なが|ま|、|$))", lambda m: "髪にブラシをかけ" + {"す": "る", "して": "て", "した": "た", "し": ""}[m["f"]]),
    ("窓を(?:ふ|拭)(?P<f>く|いて|いた|き(?=なが|ま|、|$))", lambda m: "窓を掃除" + {"く": "する", "いて": "して", "いた": "した", "き": "し"}[m["f"]]),
    ("(?<=[猫犬虎]が)(?:大きく)?伸びを(?=する|して|した|し(?:なが|ま|、|$))", "背中を伸ば"),
    ("(?<=背中を伸ば)する", "す"),
    ("(?<=猫が)毛(?:づくろい|繕い|づくろ)を?(?P<f>する|して|した|し(?=なが|ま|、|$))",
     lambda m: "自分の体をなめ" + {"する": "る", "して": "て", "した": "た", "し": ""}[m["f"]]),
    ("にじゃれ(?:つ[くい])?(?P<f>る|て|た|(?=なが|ま|、|$))", lambda m: "で遊" + {"る": "ぶ", "て": "んで", "た": "んだ", "": "び"}[m["f"]]),
    ("体を(?:ぶるぶる|ブルブル)(?:と)?(?:震わせ|振るわせ)", "体を振っ"),
    ("(?:ぴょんぴょん|ピョンピョン)(?:と)?(?=[跳は飛ジ])", ""),
    ("潮を[吹噴]", "水を吹き上げ"),
    ("(?<=水を吹き上げ)(?:く|き(?=なが|ま|、|$))", lambda m: "る" if m[0] == "く" else ""),
    ("(?<=水を吹き上げ)い(?=[てた])", ""),
    ("(?<=花)に(?:とま|止ま|留ま)(?=[るっりれ])", "の上に座"),
    ("(?:のそのそ|のっそり|ノソノソ)(?:と)?", "ゆっくり"),
    ("(?<=[髪毛]が)風になび(?P<f>く|いて|いた|き(?=なが|ま|、|$))", lambda m: "風に揺れ" + {"く": "る", "いて": "て", "いた": "た", "き": ""}[m["f"]]),
    ("(?<=旗が)風に(?:はため|なび)(?P<f>く|いて|いた|き(?=なが|ま|、|$))", lambda m: "風に揺れ" + {"く": "る", "いて": "て", "いた": "た", "き": ""}[m["f"]]),
    ("(?<=波が)(?P<x>岩|岩場)に砕け(?!散)(?P<f>る|て|た)", lambda m: m["x"] + "にぶつか" + {"る": "る", "て": "って", "た": "った"}[m["f"]]),
    ("カーブを曲が(?P<f>る|って|った|り(?=なが|ま|、|$))", lambda m: "曲がり角を走" + m["f"]),
    ("(?<=ロケットが)打ち上が(?P<f>る|って|った|り(?=なが|ま|、|$))", lambda m: "打ち上げられ" + {"る": "る", "って": "て", "った": "た", "り": ""}[m["f"]]),
    ("(?P<x>侍|武士|騎士|剣士|忍者)同士", lambda m: "二人の" + m["x"]),
    ("(?<=[刀剣]で)斬り合(?=[うっい])", "戦"),
    ("(?<!パン)生地を(?=こね|捏ね)", "パン生地を"),
    ("寿司を握(?P<f>る|って|った|り(?=なが|ま|、|$))", lambda m: "寿司を作" + m["f"]),
    ("(?<=[トズムー]が)とろけ(?=[るてた])", "溶け"),
    ("カメラ目線で", "カメラを見て"),
    ("(?<=茶を)すす(?P<f>る|って|った|り(?=なが|ま|、|$))", lambda m: "飲" + {"る": "む", "って": "んで", "った": "んだ", "り": "み"}[m["f"]])))


def plain_words(text):
    """翻訳モデルが取り違える言い方を、同じ意味で正しく訳される言い方に直す。"""
    def flutter(match):
        x, form = match["x"], match["form"]
        x = "桜の花びら" if x.startswith("桜") else "花びら" if x == "花" else x
        end = _CALM_FORMS.get(form) if form in _CALM_FORMS else "る" if form.endswith("る") else "て"
        blown = {"る": "飛ぶ", "て": "飛んで", "": "飛び"}[end] if "風" in match["how"] and form in _CALM_FORMS else "落ち" + end
        return x + match["how"] + blown
    if not _NO_ANIME.search(text):
        text = _ANIME_LOOK.sub("アニメスタイルの", text)
    text = text.replace("湯気", "蒸気")  # 「湯気」は hot water や feel good になる。「蒸気」は steam と訳される
    for pattern, plain in _ACT_WORDS:
        text = pattern.sub(plain, text)
    text = text.replace("桜吹雪", "桜の花びら").replace("花吹雪", "花びら")
    return _FLUTTER.sub(flutter, text)


# 指示にあれば、英文にも必ず要る物と動作。(指示の語, 英文にあればよい語の頭, 無いときに補う英語)。
# 翻訳モデルは、長い文や短い文の一部を落とす。絵のモデルは文法より語を見るので、落ちた語は終わりに並べれば伝わる。
# 補うのは、指示の語と英語が 1 対 1 に決まる物だけにする。別の意味もある語（空、月日、そば）は入れない。
_THINGS_ASKED = (
    ("湯気", "steam(?!y)", "rising steam"),
    ("女の子|少女|美少女", "girl|maiden|daughter", "girl"), ("男の子|少年", "boy|lad\\b|sons?\\b|young man", "boy"),
    ("女性|女の人", "wom[ae]n|lad(?:y|ies)|female|bride", "woman"), ("男性|男の人", "m[ae]n\\b|gentlem|male|guy", "man"),
    ("子供|子ども|こども", "child|kid|boy|girl|sons?\\b|daughter", "child"),
    ("赤ちゃん", "bab(?:y|ies)|infant", "baby"), ("おじいさん", "grand|old|elder", "old man"), ("おばあさん", "grand|old|elder", "old woman"),
    ("(?<!負け)犬", "dog|pup|hound", "dog"), ("猫", "cats?\\b|kitten|kitty", "cat"), ("(?<![てびじ])馬(?!が合)", "horse|pony|stallion|mare", "horse"),
    ("(?<!焼き)鳥|小鳥", "bird", "bird"), ("魚", "fish", "fish"),
    ("(?<!押し)(?<!回し)(?<!火の)車", "cars?\\b|vehicle|auto|truck|vans?\\b", "car"), ("電車|列車", "train|tram|railway", "train"), ("自転車", "bicycle|bik|cycl", "bicycle"),
    ("飛行機", "plane|airplane|aircraft|jet|airliner", "airplane"), ("(?<!助け)船", "ship|boat|vessel|ferry|yacht", "ship"),
    ("傘", "umbrella|parasol", "umbrella"), ("花火", "firework|sparkler", "fireworks"),
    ("(?<![汗光炎花]の)滝", "waterfall|cascade", "waterfall"), ("虹", "rainbow", "rainbow"), ("(?<![雲人火光炎血砂緑花]の)海", "seas?\\b|seaside|seashore|ocean|beach|marine|underwater", "sea"),
    ("(?<![天人光血車]の)川(?!の字)", "river|stream|creek|brook", "river"), ("(?<![本宝人砂品器物]の)(?<!ゴミの)(?<!ごみの)山(?!の手)", "mount|hill|peak|mt\\b", "mountain"),
    ("(?<![涙血火光炎花矢星]の)雨(?!が上が|があが|の?あがり|も上が)", "rain|shower|drizzl|downpour|wet", "rain"), ("雪(?!の女王)", "snow", "snow"), ("霧(?!が晴)", "fog|mist|haz", "fog"),
    ("(?<!光の)森(?!の美女|[ 　][一-鿿]{1,3}(?:[がはのとを]|$))", "forest|wood|jungle|grove", "forest"), ("街|町", "city|cities|town|street|village|urban", "city"),
    ("満月|月(?=が(?![替変明])|の光)", "moon", "moon"), ("星(?![0-9０-９一二三四五]|の王子)", "stars?\\b|starry|starlight|starlit", "stars"), ("桜", "cherr|sakura", "cherry blossoms"),
    ("(?<!高嶺の)(?<!両手に)(?<!話に)花(?!の都)", "flower|blossom|bloom|petal|floral|rose|tulip|sunflower", "flowers"), ("花びら", "petal|blossom|flower", "flower petals"),
    ("夕日|夕焼け|夕陽", "sunset|(?:setting|evening) sun|sun|dusk|twilight|evening|afterglow", "sunset"),
    ("朝日|朝陽", "sunrise|sun|dawn|morning", "sunrise"), ("煙", "smok", "smoke"), ("炎", "flame|fire|blaz|burn", "flames"),
    ("剣|刀", "sword|blade|katana", "sword"), ("帽子", "hats?\\b|caps?\\b", "hat"), ("着物", "kimono", "kimono"), ("ドレス", "dress|gown", "dress"),
    ("ラーメン", "ramen", "ramen"), ("味噌汁|みそ汁", "miso", "miso soup"), ("おでん", "oden", "oden"), ("うどん", "udon|noodle", "udon noodles"),
    ("寿司", "sushi", "sushi"), ("ケーキ", "cake", "cake"), ("コーヒー", "coffee", "coffee"), ("紅茶|お茶(?!の間|を濁)", "teas?\\b|teacup", "tea"),
    ("ご飯", "rice|meal|breakfast|lunch|dinner|supper|food|eat", "rice"), ("スープ", "soup|broth", "soup"))
# (指示の語, 英文にあればよい語の頭, 無いときに補う英語, 前にこの形があれば別の意味)。最後の形は、同じ区切りの中の、動作の語より前で見る。
_DRINKS = ("水", "湯", "茶", "コーヒー", "珈琲", "ココア", "牛乳", "ミルク", "ジュース", "酒", "ビール", "ワイン", "スープ", "汁", "ラテ", "ソーダ",
           "コーラ", "サイダー", "シャンパン", "カクテル", "ウイスキー", "飲み物", "ドリンク", "シェイク", "スムージー", "ラムネ", "何か")
_WAVE = re.compile("手を振(?:る(?![うわ])|って(?!歩|走|行進|進)|りなが|り(?:続|合|返)|りま[すし]|り?(?=[、。]|$))")
_ACTS_ASKED = (
    (_WAVE.pattern, "wav", "waving", "握$|握手"),  # 「振り上げる」「振り下ろす」「振り切る」「振り回す」は、別の動き
    ("(?<![一-鿿])歩(?:く|いて|きなが|きま[すしわ])", "walk|stroll|strid|step|wander|hik|march|pac", "walking", None),
    # 「人生を振り返る」は考える動作。体の向きを変えるのは、「を」が無いときと、「後ろを」のような向きのとき
    ("振り向[かきくいけ]|振り返[るっ]|振り返り(?=なが|ま[すし]|[、。]|$)|ふりむ[かきくいけ]|ふりかえ[るっ]", "turn|back", "looking back",
     "(?<!後ろ)(?<!うしろ)(?<!背後)(?<!こちら)(?<!こっち)(?<!カメラ)を[^を]{0,6}$"),
    ("(?<![一-鿿])踊(?!り場|り食|り終|り疲|らされ)", "danc", "dancing", "(?:心|胸|血|肉|文字|見出し)[がも][^、。]{0,4}$"),
    ("泳(?:ぐ|いで|ぎ(?:なが|回|続|ま[すし]))", "sw[iau]m", "swimming", "(?:目|視線|のぼり)[がも][^、。]{0,4}$"),
    ("(?<![一-鿿])飛(?:ぶ|んで|びなが|び回|びま[すし])", "fly|flies|flew|flown|flight|soar|jump|leap|glid|hover|hop", "flying",
     "(?:火花|火の粉|しぶき|汗|血|つば|唾|野次|ヤジ|話|首|噂|うわさ|声|指示|注文|記憶|意識|理性|文字|データ)[がも][^、。]{0,4}$"),
    ("ジャンプ(?=し|する|中|[、。]|$)|跳(?:ぶ|んで|びなが)|跳ね(?!上げ|橋|返|除)", "jump|leap|hop|bounc", "jumping",
     "(?:髪|毛|毛先|寝癖|水|泥|油|しぶき|心|心臓|値段|売上)[がも][^、。]{0,4}$"),
    ("微笑|ほほえ|ほほ笑|笑顔|(?<![一-鿿])笑(?:う(?!膝)|って|った|いなが|いま[すし])", "smil|laugh|grin|giggl|chuckl", "smiling", "[膝ひざ][がも][^、。]{0,4}$"),
    ("(?<![一-鿿])泣(?:く|いて|きなが|きま[すし])", r"cry|cries|cried|weep|wept|sob|tear(?!s? (?:the|an?|up|apart|letters|papers?)\b)", "crying", None),
    ("(?<![一-鿿])(?:眠(?:る(?!街|町|都|森|海|山|宝|財|遺)|って|った|りま[すし])|寝(?:る|て))", "sle[ep]|asleep|nap|doz|slumber|lying|lie|bed", "sleeping",
     "[下底中墓]に[^、。]{0,4}$"),
    ("(?<![一-鿿])座(?:る|っ|りま[すし])", "sits?\\b|sitting|sat\\b|seat", "sitting", None),
    ("(?<![一-鿿])食べ(?:る|て|なが|ま[すし])", "eat|ate\\b|din(?:e|ing)|feed|bit(?:e|ing)|have|having|has|munch|nibbl", "eating", None),
    # 薬、息、涙、条件を「飲む」は、飲み物を飲む絵ではない
    ("(?<![一-鿿])飲(?:む|んで|みなが|みま[すし])", "dr[iau]nk|sip|have|having|has", "drinking",
     "".join(f"(?<!{drink})" for drink in _DRINKS) + "を[^を]*$"),
    ("(?<![一-鿿])歌(?:う|って|いなが|いま[すし])", "s[iau]ng|song", "singing", None))
# 「走る」は、乗り物や道、稲妻、痛みにも使う。人や動物が走るときだけ補う。
_RUNS = re.compile("(?<![一-鿿])走(?:る|って|りなが|りま[すし]|り回|り出|り抜)")
_RUNNING = r"r[ua]n|rac|dash|gallop|sprint|jog|rush|charg|driv|rid|cycl|bik|speed"
_VEHICLE = re.compile("車|バス|バイク|船|トラック|タクシー|ボート|新幹線|そり|スキー|スケート")
_NOT_LEGS = re.compile("緊張|動揺|衝撃|戦慄|痛み|激痛|痛|寒気|悪寒|震え|電流|電気|電撃|稲妻|稲光|亀裂|ひび|裂け目|噂|うわさ|虫唾|血管|傷")
_RUNNER = re.compile(rf"(?:{'|'.join(_LIVING)})(?:たち|達|ら)?(?:[一二三四五六七八九十数0-9０-９]+[人匹頭羽]|ふたり)?$")
# 花びらや葉、雪が落ちてくる様子。名前だけが訳に残ると、咲いている桜や、積もった雪の絵になる。
# 「葉の落ちた木」「雪が降った朝」「降り積もった雪」は、もう落ち終わっている。「散りばめる」「舞台」は別の語。
_FALLS = ("(?:舞(?![台妓踊子扇姫]|い(?:上が|戻))|散(?!った|らば|らか|り(?:ば|敷|積|終)|[策歩髪乱])|降(?!った|り(?:積|止|や|終)|[参格])"
          "|落ち(?!た|てい?る|[着込合度]|ぶれ|ぬ))")
# 「雪の中で舞う少女」「桜が咲く庭で舞う蝶」は、落ちてくる物が別なので、間に「で」「た」「咲」があれば読まない。
_FALLING_NOW = rf"(?:が[^、。がはをでた咲積]{{0,8}}|の){_FALLS}"
_FALLING_THINGS = ((rf"桜吹雪|(?<![一-鿿])桜(?:の花(?:びら)?)?{_FALLING_NOW}", "falling cherry blossom petals"),
                   (rf"花吹雪|(?<!桜の)(?<!桜の花)(?<![一-鿿])(?:花|花びら){_FALLING_NOW}", "falling flower petals"),
                   (rf"(?<![一-鿿])(?<!言の)(?:落ち葉|枯れ葉|葉|葉っぱ|紅葉){_FALLING_NOW}", "falling leaves"),
                   (rf"(?<![一-鿿])(?:猛)?吹雪(?=[がのにでをは、。]|$)|(?<![一-鿿])(?:粉|ぼたん|大|初|小|淡)?雪{_FALLING_NOW}", "falling snow"))
_FALLING = r"fall|fell|flutter|scatter|drift|fly|flies|flew|danc|blow|blew|swirl|float|snowing|snowfall|snowstorm|blizzard"
# 無い、やんだ、消えた、これから起こる、望むだけ、たとえに使っただけの物と動作は、絵に出してはいけない。
# 「降る前」「降る5分前」「散る一週間前」。
_HOW_LONG = "(?:直|少し(?:だけ)?|すぐ|ちょっと|しばらく|[0-9０-９一二三四五六七八九十数何半]+(?:秒|分|時間|日|週間|[かヶカケ]月|年)半?)?"
_NOT_SHOWN = ("(?![^、。]{0,6}(?:な[いし]|なけれ|無[いしく]|なく|ません|ず(?=[に、。]|$)|以外|抜き|やん|止ん|やみ|止み|禁止|不要|やめ|止め|消え|溶け|とけた|隠れ|沈んだ|終わ"
              "|失[っいう]|忘れ|[探捜]|思い出|こらえ|我慢|惜し|[りちきえ]そう(?![にな])|枯れ|(?:降り|散り|落ち|咲き|出|上がり)そう|[いりきみびしち見]たい|降れば|を歌|たら(?=[、。]|$)|かも|まで|のを待|苦手|欲し|ほし[いが]|だけにな)"
              f"|[^、。]{{0,9}}[るうすくむぶぐつ]{_HOW_LONG}前(?:[夜日]|(?![一-鿿を]))"
              "|[^、。]{0,6}も[^、。]{0,6}な[いく]|[^、。]{0,3}散(?:った|り終)|[^、。]{0,8}季節の前"
              f"|{_HOW_LONG}前(?:[夜日]|(?![一-鿿を]))|[りちい]{{1,2}}そう|[れえ]ば|っ?て?いた(?=[一-鿿])"
              "|[うる]?の?(?:よう(?![すや])|ごと)|みたい|の?ふり|ほど|つもり|予定|予報|予感|夢|な(?=[、。]|$)|[ただ](?:あと|後(?!ろ)|跡|こと)"
              "|の(?:あと|後(?!ろ)|頃|ころ|とき|時代?|声|鳴き声|[音声香匂]|におい|気配|名前|足跡|代わり|手も借り|耳[にをの]|目をし|しっぽを|目線|巣頭)"
              "|と(?:いう|名[乗付づ]|呼)|に(?:なりた|似|見立|たとえ|例え|人気|向け)|[はもがと]?[^、。]{0,4}[、。](?:どちら|どれ|いずれ)も)")
_NOT_YET = "もうすぐ|まもなく|間もなく|これから|いつか|もし"
_ANOTHER_DAY = re.compile(f"{_NOT_YET}|明日|あした|昨日|きのう|昨夜|昨晩|かつて|昔")
_NOT_YET = re.compile(_NOT_YET)
_WEATHER = ("rain", "snow", "fog", "rainbow", "fireworks")
# かぎかっこの中は、作品や店の名前、せりふのことが多い。映す物とは限らないので、補いの手がかりにしない。
_QUOTED = re.compile("「[^」]*」|『[^』]*』|“[^”]*”|\"[^\"]*\"")
_NAMED = re.compile("(?:名前?|名称|愛称|題名|タイトル|店名|曲名)[はがも][^、。]{0,4}$")
# 物の名前のすぐあとに来てよい語。「車いす」「雪だるま」「森さん」「花ちゃん」のように、ほかのひらがなが続けば別の語か人の名前。
_AFTER_THING = (r"(?=$|[^ぁ-んァ-ヶー一-鿿々]|[がをにはへでや]|も(?!り)|と|の(?![りち])|から|まで|だけ|など|たち|達|ばかり|ふたり|ひとり"
                r"|[一二三四五六七八九十百数]+(?:[人匹頭羽本輪台隻両枚面軒杯個着組名機艘]|つ))")
_ADDED_LIMIT = 4  # 補う語の数の上限。多すぎると、元の文の中身より強く絵に出る


def _runs_on_foot(source):
    """「走る」が、人や動物の足で走ることか。「緊張が走る」「道が海沿いを走る」は、走る人の絵ではない。"""
    if _VEHICLE.search(source) or _NOT_LEGS.search(source) or not any(living in source for living in _LIVING):
        return False
    subject = re.search(f"([^、。が]*)が(?!ら)(?:ながら|[^、。が])*(?:{_RUNS.pattern})", source)
    return not subject or bool(_RUNNER.search(subject[1]))


# 部屋や乗り物の中では、雪も花びらも窓の外にある。絵のどこが窓かは分からず、部屋の中に降らせてしまうので、描き足さない。
_INSIDE = re.compile("窓|部屋|室内|屋内|店内|車内|機内|船内|教室|廊下|台所|キッチン|リビング|寝室|風呂|カフェ|喫茶|食堂|居酒屋|オフィス|図書館|体育館|美術館|映画館|水中|海中|海底|水槽|宇宙"
                     "|こたつ|コタツ|炬燵|暖炉|囲炉裏|ソファ|ベッド|布団|座席|運転席|助手席|カウンター|地下|トンネル|スーパー(?!マン|カー|ヒーロー)|コンビニ|デパート|病院|病室|ギャラリー|洞窟|バー(?=[でのに])"
                     "|(?:家|車|バス|電車|列車|汽車|新幹線|タクシー|テント|教会|店|建物|小屋|温室|城|寺)の(?:中|なか)|(?:電車|バス|列車|タクシー|家|自宅)で"
                     r"|\b(?:windows?|indoors?|inside|room|bedroom|kitchen|classroom|cafe|café|restaurant|library|office|underwater|aquarium|outer space|sofa|couch|bed|fireplace|bar|tent|tunnel|subway"
                     r"|gallery|museum|hospital|bathtub|bowl|(?:back|driver'?s|passenger) seat|in (?:a|the) (?:car|bus|train|taxi)|(?:falling|raining|snowing) outside)\b", re.IGNORECASE)
# 名前に部屋や店の語があっても、外の場面。
_OUTSIDE = re.compile("オフィス街|地下鉄の入口|カフェテラス|(?:カフェ|喫茶店|図書館|美術館|映画館|病院|教室|体育館|食堂|居酒屋|デパート|コンビニ)の(?:前|外観|庭|入口|屋根|屋上)"
                      r"|窓の?(?:明かり|灯り?|光)|窓から(?:光|明かり|灯り)が?(?:も|漏)れ|\b(?:office (?:street|district)|(?:glowing|lit|lighted) windows?)", re.IGNORECASE)
# 絵柄や作品の中、たとえに使った雪や花びらは、場面の中を降っていない。
_IN_ARTWORK = re.compile("柄|模様|描かれ|描いた|刺青|入れ墨|タトゥー|屏風|絵本|絵はがき|掛け軸|切手|スノードーム|ネイル|模型|プリント|ゲーム|タイトル|ポスター|ロゴ|アニメを見|映画を見|写真を"
                       "|(?:舞う|降る|散る)(?:着物|浴衣|ワンピース|ドレス|Tシャツ|傘|扇子|皿)|のよう|みたい|ごと[くき]"
                       r"|\b(?:patterns?|paintings?|posters?|printed|prints?|globe|titled|tattoo|logo|confetti|debris|like)\b", re.IGNORECASE)
_PETAL_NAMES = "(?:桜|さくら|サクラ)(?:の花(?:びら)?|吹雪)?|花びら|花吹雪|花"
_LEAF_NAMES = "落ち葉|落葉|枯れ葉|枯葉|木の葉|葉っぱ|葉|紅葉|もみじ|モミジ|銀杏|イチョウ"
_FALLING_FORMS = ("(?:舞(?![台妓踊子扇姫]|い(?:上が|戻))|散(?!った|らば|らか|らな|り(?:ば|敷|積|終)|[策歩髪乱])|降(?!った|って(?:い?た|濡)|ら[なずぬ]|り(?:積|止|や|終|そう|出しそう)|[参格])"
                  "|ふ(?=[るり](?!そう|積))|ちらつ|ちらちら|落ち(?!た|てい?る|[着込合度]|ぶれ|ぬ|葉))")
_NAME_START = "(?<![一-鿿々ァ-ヶー])"


def _falls_now(names):
    """names が、いま落ちている言い方。「雪が降る」「雪降る」「雪が、しんしんと降る」「降りしきる雪」「風に舞う花びら」。"""
    return (f"{_NAME_START}(?:{names})(?:[がもの]、?|(?=[降舞散]))[^、。がはをでた咲積]{{0,8}}?{_FALLING_FORMS}"
            f"|(?:降り(?:しき|続)|降|舞い散|舞い落ち|舞い降り|舞|散|落ち|ちらつ)[るうく](?:{names})(?![柄畑火屋束])")


_IN_IT = "の(?:中|なか)(?=[をでに、]|$)(?!に(?:埋|う[まず]))"  # 「雨の中止」「雪の中に埋もれた」は、降っている中ではない
# 天気だけを 1 語で添えた形（傘をさす女性 雨。雪、狐）
_WORD_ALONE = r"(?:(?<=[、。\s])|^)(?:{})(?=[、。\s]|$)(?!\s*(?:な[しい]|無し|抜き))(?![、。\s]*(?:溶け|とけ|上がり|あがり|やん|止ん))"
_CAUGHT_IN = "に(?:も)?(?:降られ|打たれ|うたれ)(?!た|てい?た)"  # 「雨に打たれた花」は、降ったあとかもしれない
_FALLS_IN_VIEW = tuple((kind, re.compile(pattern)) for kind, pattern in (
    ("petals", f"(?:桜|花)吹雪|{_falls_now(_PETAL_NAMES)}"),
    ("leaves", _falls_now(_LEAF_NAMES)),
    ("snow", f"(?<![一-鿿])(?:猛)?吹雪|{_NAME_START}(?:粉|大|小)?雪{_IN_IT}|{_falls_now('(?:粉|ぼたん|大|初|小|淡)?雪|ゆき(?=が[降ふ])')}"
             f"|{_WORD_ALONE.format('(?:粉|大|小)?雪')}|{_NAME_START}雪{_CAUGHT_IN}"),
    ("rain", f"土砂降り|どしゃ降り|どしゃぶり|豪雨|夕立|{_NAME_START}(?:大|小|霧|長|にわか|通り|春|秋)?雨{_IN_IT}|{_falls_now('(?:大|小|霧|長|にわか|通り)?雨')}"
             f"|{_NAME_START}雨の(?=日の|夜|朝|街|町|港|森|公園|庭|路地|東京|京都|大阪|渋谷|新宿|横浜|札幌|交差点|都会|歩道|参道|田舎|海|高速道路|道路|石畳|商店街|大通り|裏通り|校庭|グラウンド|神社|寺|橋)"
             f"|{_NAME_START}(?:大|小|霧|にわか)雨の(?=[一-鿿ァ-ヶー]{{1,8}}(?:[をでにがと、。]|$))(?!(?:翌|前|後|被|影|予|警|情|日|音|声|匂|中|季|対|災|原|ニュース|せい))"
             f"|{_WORD_ALONE.format('(?:大|小|霧|にわか)?雨')}|{_NAME_START}(?:大|小|霧|長|にわか|通り)?雨{_CAUGHT_IN}"),
    ("fireflies", "(?<![一-鿿])(?!(?:蛍|ホタル|ほたる)[がはも]?(?:大?好き|嫌い|苦手|怖))(?:蛍(?![光石袋]|の(?:墓|光を歌))|ホタル(?!イカ|ブクロ)|ほたる(?!いか))"),
    ("sparks", "火の粉")))
_OVER = re.compile("[^、。]{0,6}(?:おさま|収ま|治ま|去っ|去り|過ぎ|降ら[ずなぬ]|上がり|あがり|季節|前|止|やん|やみ|なら|そう(?:[なに]|$))")
_OF_OTHERS = re.compile("[^春夏秋冬朝夜昼夕国町村街森山海都雨][のな]$")  # 「お札の雨」「流れ星の雨」


def flowing_asked(prompt):
    """指示にある、絵の中で流れる物（flowing.KINDS の名前）。題名やせりふの中の水は数えない。"""
    try:
        from flowing import asked
    except ImportError:
        from moviemaker.flowing import asked
    return asked(_QUOTED.sub("〓", prompt), bool(_JAPANESE.search(prompt)))


def moving_things(prompt):
    """指示に、絵の中を時間の流れで動く物（雪、川、雲など）があるか。"""
    return bool(falling_asked(prompt) or flowing_asked(prompt))


def falling_asked(prompt):
    """指示が頼んでいる、絵の中を落ちる物や漂う物の種類（falling.KINDS の名前）。頼んでいないか、読み切れなければ空。"""
    source = _QUOTED.sub("〓", prompt)
    if _INSIDE.search(_OUTSIDE.sub("〓", source)) or _IN_ARTWORK.search(source):
        return ""
    if not _JAPANESE.search(prompt):
        try:
            from falling import in_english
        except ImportError:
            from moviemaker.falling import in_english
        return in_english(source)
    for kind, pattern in _FALLS_IN_VIEW:
        for match in pattern.finditer(source):
            before, after = re.split("[、。]", source[:match.start()])[-1], source[match.end():]
            if (re.match(_NOT_SHOWN, after) and not _OVER.match(after) and not _ANOTHER_DAY.search(before)
                    and not (kind == "rain" and _OF_OTHERS.search(before))):
                return kind
    return ""


def missing_words(source, translated):
    """指示（source）にある大事な物と動作のうち、英文（translated）に無い物の英語。"""
    if _JAPANESE.search(translated):
        return []  # 訳せずに日本語のまま残った文では、落ちたかどうかを見分けられない

    def has(words):
        return re.search(rf"\b(?:{words})", translated, re.IGNORECASE)

    def asked(pattern, unless=None, other_time=None):
        """指示に、その物や動作が、今の画面に映る物として書かれているか。"""
        for match in re.finditer(f"(?:{pattern}){_NOT_SHOWN}", source):
            before = re.split("[、。]", source[:match.start()])[-1]
            if not (unless and re.search(unless, before) or other_time and other_time.search(before)):
                return True
        return False

    source = _QUOTED.sub("〓", source)
    missing = []
    if _ANIME_ASKED.search(source) and not _NO_ANIME.search(source) and not re.search("カートゥーン|漫画", source) and not has("anime"):
        missing.append("anime style")
    for thing, words, english in _THINGS_ASKED:
        # 前に漢字やカタカナが付く物は、別の語（紙吹雪の雪、電車の車）の一部なので見ない。
        found = asked(rf"(?<![一-鿿々ァ-ヶー])(?:{thing}){_AFTER_THING}", _NAMED, _ANOTHER_DAY if english in _WEATHER else None)
        if found and not has(words):
            missing.append(english)
    for falling, english in _FALLING_THINGS:
        if asked(falling, None, _ANOTHER_DAY) and not re.search("吹雪の(?:刺青|入れ墨|タトゥー|柄|模様|着物|浴衣|絵)", source) and not has(_FALLING):
            missing = [word for word in missing if word.rstrip("s") not in english and word != "flower petals"]
            missing.append(english)
            break
    for act, words, english, unless in _ACTS_ASKED:
        if asked(act, unless, _NOT_YET) and not has(words):
            missing.append(english)
    if _runs_on_foot(source) and asked(_RUNS.pattern, None, _NOT_YET) and not has(_RUNNING):
        missing.append("running")
    return missing[:_ADDED_LIMIT]


# ひらがなで書いた名詞の、翻訳モデルに正しく伝わる書き方。ひらがなのままだと、りすが fly、ぞうが dog、
# 電車が gurneys になり、頼んだ物が絵に出ない。書き換えた形が正しく訳されることを、翻訳モデルで確かめた語だけを入れる。
_KANA_NAMES = {
    "しろくま": "シロクマ", "こねこ": "子猫", "こいぬ": "子犬", "ねこ": "猫", "いぬ": "犬", "きつね": "狐", "ひつじ": "羊", "ヒツジ": "羊",
    "たぬき": "アライグマ", "タヌキ": "アライグマ", "狸": "アライグマ", "ぺんぎん": "ペンギン", "ひよこ": "ひな", "ヒヨコ": "ひな",
    "らいおん": "ライオン", "ぱんだ": "パンダ", "くじら": "クジラ", "さかな": "魚", "ことり": "小鳥", "ふくろう": "フクロウ",
    "からす": "カラス", "すずめ": "スズメ", "ちょうちょ": "蝶々", "とんぼ": "トンボ", "きょうりゅう": "恐竜", "おばけ": "お化け",
    "おひめさま": "お姫様", "ゆきだるま": "雪だるま", "でんしゃ": "電車", "ひこうき": "飛行機", "くるま": "車"}
# どの書き方でも yakuza や the Himalayas になる。漢字の直後の物（気象衛星ひまわり）は、花ではない名前のことがあるので直さない。
_SUNFLOWER = re.compile(r"(?<![一-鿿])(?:ひまわり|ヒマワリ|向日葵)")
# ひらがなやカタカナのままだと、花が訳に出ない。「嫌なのはなぜ」「好きなのはなに」のような並びは、花ではないので直さない。
_RAPESEED = re.compile(r"(?:^|(?<=[、。，,\s])|(?<=[のとやい]))なのはな(?=畑|ばたけ|[がとのをやはも]|に(?!か)|[、。，,\s]|$)|ナノハナ")
_RISING = re.compile("(?:朝日|太陽|月)が昇")
_ROSE = re.compile("バラ|ばら|薔薇|[昇登起]|上[がるっ]|のぼ|あが")
# 「笹」は noodles や broom になる。同じ形の植物で、正しく訳される「竹」に直す。笹舟、笹団子、笹川のような別の物と名前は直さない。
_BAMBOO_GRASS = re.compile(r"(?<![一-鿿])笹(?=の|[がをにはもとや]|だけ|飾り|藪|やぶ|林|[、。，,\s]|$)")
# 「竹と笹」のように 2 つを並べた文は、同じ語が並ぶので直さない。「竹林で笹を食べる」は直す。
_BOTH_BAMBOOS = re.compile("竹[^、。\\s]{0,2}[とや・、]笹|笹[^、。\\s]{0,2}[とや・、]竹")
# 動詞や助詞の並びにも同じ字が出る語（家にかえる、写真をとりに、人がいるか、目の下のくま）。前後の字を狭く見る。
_KANA_SHORT = {"くま": "熊", "りす": "リス", "ぞう": "象", "かめ": "亀", "とり": "鳥", "ぶた": "豚",
               "うし": "牛", "うま": "馬", "とら": "虎", "ちょう": "蝶", "ふね": "船", "おに": "鬼"}
# 動詞と同じ字の語（友達とかえる、父のかえるを待つ、傘、いるか）。文の頭か、様子の語かほかの動物のあとで、助詞が続くときだけ直す。
_KANA_VERB = {"かえる": "カエル", "いるか": "イルカ", "さる": "猿"}
# 目のまわりの「くま」の話。この語がある指示では、くまを動物に直さない。
_EYE_SHADOW = re.compile("目|まぶた|顔|寝不足|徹夜|眠れ|化粧|疲れ|濃い|ひどい|くまができ")
# 同じ字で、動物や乗り物でない言い方。
_KANA_IDIOM = re.compile(
    r"[^、。いな]くるまで|くるま座|[もにの]いぬ(?=[一-鿿、。])|いぬがみ|ことりと|(?:くま|いぬ|からす|きつね)やま|くまもと|[、。]いるか[をは]|"
    r"狸[寝親小]|たぬき寝|とらの巻|(?:写真|コンサート|寄席)のとり|(?:酒の|月を)さかな|とりを(?:飾|かざ|務|つと|任)|うま[がの](?:合|あ)|ふねを(?:漕|こ)|いぞう(?=[、。]|$)|(?:水の|古い)かめ|"
    r"さかなで[すしるた]|とんぼ(?:返|がえ)|きつね色")
_KANA_CALL = "さん|ちゃん|たち"
_KANA_NAME = re.compile(
    rf"(?:(?<![ぁ-ん])|(?<=[がはをにでもとのやないるた]))(?P<name>{'|'.join(_KANA_NAMES)})(?={_KANA_CALL}|[^ぁ-ん]|[がはをにでもとのやへ]|$)"
    rf"|(?:^|(?<=[、。，,\s])|(?<=[しさない一-鿿]い)|(?<=[きさ]な)|(?<!目の)(?<!下の)(?<=の)|(?<=[一-鿿ァ-ヶん]と)|(?<=うさぎと)|(?<=ねこと)|(?<=いぬと)|(?<=や))"
    rf"(?P<short>{'|'.join(_KANA_SHORT)})(?={_KANA_CALL}|[がはを]|の(?![がはをよ])|と(?!め)|も(?!し)|[、。，,\s]|$)"
    rf"|(?:^|(?<=[、。，,\s])|(?<=[しさない一-鿿]い)|(?<=[きさ]な)|(?<=うさぎと)|(?<=ねこと)|(?<=いぬと))"
    rf"(?P<verb>{'|'.join(_KANA_VERB)})(?={_KANA_CALL}|[がはを])")


_OFFICE_LADY = re.compile(r"(?<![A-Za-zＡ-Ｚａ-ｚ])(?:OL|ＯＬ)(?![A-Za-zＡ-Ｚａ-ｚ])")


def kana_names(text):
    """ひらがなの動物や乗り物の名前と「ひまわり」「なのはな」を、翻訳モデルが読める書き方に直す。"""
    text = _RAPESEED.sub("菜の花", _SUNFLOWER.sub("太陽花", text))
    text = _OFFICE_LADY.sub("スーツ姿の女性", text)  # 英字のままだと、訳さずに絵のモデルへ渡る
    text = text.replace("毛糸玉", "毛糸の玉")  # 1 語のままだと hair ball（毛玉）になる
    if not _BOTH_BAMBOOS.search(text):
        text = _BAMBOO_GRASS.sub("竹", text)
    kept = [m.span() for m in _KANA_IDIOM.finditer(text)]

    def rewrite(match):
        word = match[0]
        if any(start < match.end() and match.start() < end for start, end in kept) or word == "くま" and _EYE_SHADOW.search(text):
            return word
        if word in ("ひよこ", "ヒヨコ") and (text[:match.start()][-1:] not in tuple("、。 ") and match.start() or text[match.end():][:1] == "豆"):
            return "ひよこ"  # 「黄色いひよこ」「三羽のひよこ」は、ひなに直すと dove や wings に訳される
        return _KANA_NAMES.get(word) or _KANA_SHORT.get(word) or _KANA_VERB[word]
    return _KANA_NAME.sub(rewrite, text)


# 訳の英語の 1 語。ハイフンの前後は分けて数える（Cyber-bunk は 2 語）。
_ENGLISH_WORD = re.compile(r"[A-Za-z]+")
_NEAR_SPELLING = .75  # 綴りの近さ（0〜1）の下限。Tokio と Tokyo が .8、Syberpunk と cyberpunk が .89
_INFLECTION = re.compile(r"(?:'?s|e?d|es|e?r|ing|y|ly|n|an|ese|ish|al)")  # 元の語に付いて、別の正しい語を作る語尾


def repair_spelling(source, translated, vocab=()):
    """原文から綴りが決まる語が、崩れた綴りで訳に入っていれば、正しい綴りに直す。

    翻訳モデルは語を短い字の並びに分けて書くので、Tokyo を Tokio や Tokyoo、サイバーパンクを Cyber-bunk と書くことがある。
    綴りが決まるのは、原文の英字の語と、用語集にあるカタカナの語。訳に足りない数だけ、綴りの近い語を置き換える。
    翻訳モデルの語彙（vocab）に 1 つの語として有る語（Light に近い night）は、崩れた綴りではないので置き換えない。
    """
    from difflib import SequenceMatcher
    # 2〜4 語の名前（Coffee Shop）は、先に全体で比べる。1 語ずつだと、Coffee Sop's shop の shop を Shop が入っていると数える。
    names = (" ".join(_ENGLISH_WORD.findall(run)) for run in _ASCII_RUN.findall(source))
    wanted = Counter((name,) for name in names if 2 <= len(name.split()) <= 4)
    wanted.update((word,) for word in _ENGLISH_WORD.findall(source) if len(word) >= 4)
    terms = set()  # 用語集の語。正しい語 2 つに分かれて崩れることもある（Cyber-bunk）
    for word in _KATAKANA.findall(source):
        english = {**_GLOSSARY, **_LONE_WORDS}.get(word.removesuffix("スタイル"))  # style_suffix が付けた「スタイル」は外して引く
        if english:
            # 短い語は崩れると遠くなる（Passer と pastel）。「スタイル」が付くときは、style までふくめても比べる。
            forms = (english, f"{english} style") if word.endswith("スタイル") else (english,)
            wanted[forms] += 1
            terms.update(forms)
    known = {forms[0].lower() for forms in wanted}

    def plain(text):
        return re.sub(r"[\s\-]+", "", text).lower()

    def nearness(first, second):
        return SequenceMatcher(None, first, second).ratio()

    def repair(text, word, count):
        """(直した文, 語が count 回そろったか)"""
        letters, size = plain(word), len(word.split())
        others = [plain(form) for form in known if form != word.lower()]

        def broken(start, end):
            words = _ENGLISH_WORD.findall(text[start:end])
            odd = [f"▁{w}" not in vocab and f"▁{w.lower()}" not in vocab for w in words]
            # 名前より語数が多い範囲（to Koyo）は、隣の正しい語を巻き込まないように、全部の語が崩れているときだけ直す。
            return len(words) > 1 and word in terms or (all if len(words) > size else any)(odd)

        def same(found):
            short, long = sorted((plain(found), letters), key=len)
            return short == long or long.startswith(short) and bool(_INFLECTION.fullmatch(long[len(short):]))

        while True:
            tokens = list(_ENGLISH_WORD.finditer(text))
            spans = [(first.start(), last.end()) for i, first in enumerate(tokens) for last in tokens[i:i + size + 1]
                     if not re.search(r"[^A-Za-z\s\-]", text[first.start():last.end()])]
            right = [(a, b) for a, b in spans if same(text[a:b])]
            if len(right) >= count:
                return text, True
            # 正しい綴りの語と重なる範囲（of Tokyo）と、原文のほかの語は、崩れた綴りとは見ない。
            near = [(nearness(letters, plain(text[a:b])), a, b) for a, b in spans
                    if broken(a, b) and text[a:b].lower() not in known and not any(a < y and x < b for x, y in right)]
            score, start, end = max(near, default=(0, 0, 0))
            # 原文のほかの語にもっと近い綴り（Hiroshi と Hiroshima があるときの Hiroshama）は、その語が崩れた物。
            if score < _NEAR_SPELLING or any(nearness(other, plain(text[start:end])) > score for other in others):
                return text, False
            text = text[:start] + word + text[end:]

    for forms, count in wanted.items():
        for word in forms:
            translated, done = repair(translated, word, count)
            if done:
                break
    return translated


def restore_ascii(source, translated, before=None):
    """原文の英字の並びが訳に残っていなければ、訳の後ろに読点で足す。

    翻訳モデルは、日本語にまじった英語の語（作品名、撮り方の語）を落としたり、別の語に変えたりする。
    空白と - と . の違い、大文字と小文字の違い、複数形、語の順（in the style of Studio Ghibli）は見ない。
    語の途中に同じ字の並びがあるだけの物（Tokyo に対する Tokyoo）は、残っているとは見ない。綴りが崩れた語を見逃すため。
    設定の書き方に見える並び（60fps、fps:60）は足さない。
    before は、綴りを直す前の訳。何語かの並びのうち 1 語だけが直ったときに、並びの全体がそろったとは数えないために使う。
    """
    def found(run, text):
        letters = re.sub(r"[\s\-.]+", "", run.lower())
        pattern = r"[\s\-.]*".join(map(re.escape, letters))
        return bool(re.search(rf"(?<![a-z0-9]){pattern}(?:'?s|es)?(?![a-z0-9])", text.lower()))

    result, added = translated, ""
    for match in _ASCII_RUN.finditer(source):
        run = match.group(0)
        if not _HAS_LETTER.search(run) or _SETTING_LIKE.search(run):
            continue
        # 足した語もふくめて見る。同じ語を 2 回足さない（Tokyo Tower を足したあとの Tokyo）。
        # 名前の終わりの語だけが崩れたとき（Tokyo Station が Tokyo Stage）は、その場で直す。後ろに足すと、同じ名前が 2 回入る。
        head, _, tail = run.rpartition(" ")
        if head and len(tail) >= 5 and tail[0].isupper() and not found(run, result):
            broken = rf"(?<![A-Za-z]){re.escape(head)} {re.escape(tail[:3])}[a-z]*(?![A-Za-z])"
            result = re.sub(broken, lambda _: run, result, count=1)
        if not found(run, result) and not all(found(word, (before or translated) + added) for word in run.split()):
            result, added = f"{result.rstrip('. ')}, {run}", f"{added}, {run}"
    return result


# 翻訳モデルが文の頭に補う主語と、物を指すだけの言い出し。動画モデルには、指示に無い人物として伝わる。
_PRONOUN = re.compile(r"^(?:(?:Then|And|So|Now),?\s+)?(?:I|We|You|i|we|you)(?:'m|'re|'ll|'ve|'d| am| are| will| have| would)?\s+"
                      r"(?:(?:gonna|going to)\s+)?|^(?:It is|It's|This is|There is|There's|There are)\s+")
# 指示に英語で書いてある I・We・You（I love you と書いた手紙）。絵に入れたい文字や歌詞なので、補われた主語として落とさない。
# 英字の語の一部（AI、Weekly）は当てない。
_MINE = re.compile(r"私|僕|俺|わたし|ぼく|おれ|自分|うちの|我が|マイ|\bmy\b", re.I)
_WRITTEN_PRONOUN = re.compile(r"(?<![A-Za-z0-9'])(?:I|We|You)(?![A-Za-z0-9])", re.IGNORECASE)


def drop_pronoun(translated):
    """訳の各文の頭から、翻訳モデルが補った主語（I、We、You）と、It is・There is を落とす。"""
    sentences = re.split(r"(?<=[.!?])\s+", translated.strip())
    return " ".join(part for part in (_PRONOUN.sub("", sentence) for sentence in sentences) if part)


_SHAKE_HAND = re.compile(r"\b(?P<verb>shakes?|shaking|shook)(?=(?: \w+)? hands?\b)", re.IGNORECASE)
_WAVE_FORMS = {"shake": "wave", "shakes": "waves", "shaking": "waving", "shook": "waved"}
_ANIME_STYLE = re.compile(r"\b(?:animat(?:ed|ing|ion)|cartoon)(?:(?P<space>[ -])style\b)|\banimated\b", re.IGNORECASE)
# 「アニメーション」は、日本のアニメに限らないので直さない。
_ANIME = re.compile("アニメ(?!ー)")
# 画風を頼む言い方。「アニメを見る」「アニメショップ」「アニメのポスター」は、アニメの絵を頼んでいない。
_ANIME_ASKED = re.compile(rf"アニメ(?:風|調|っぽ|ちっく|みたい|スタイル|タッチ|塗り|絵|画|作画|キャラ|美?少女|で?(?=[、。 　]|$)|の(?!{_ANIME_WORK}))")
_CARTOON = re.compile(r"\b(?:cartoons?|animations?|animated)\b", re.IGNORECASE)
# 「滝」の訳の falls は、続く動詞の fall と並ぶと、滝の絵にならない。
_FALLS_NOUN = re.compile(r"\b(?P<the>(?:the|a|big|large|great) )falls(?: (?P<verb>fall|flow|pour|run)\b)?", re.IGNORECASE)
_TWO = ("二人", "ふたり", "2人", "２人")
_THE_TWO = re.compile(r"^(?:The two|Both) of (?:us|them|you)\b|^The two(?= (?:who|that|we|at|in|on)\b)")
_TWO_DOING = re.compile(r"^Two(?= [a-z]+ing\b)")
# 「笑う二人」は動きの語のすぐあとに「二人」が来る。「笑う女の子二人」の Two smiling girls は、直さなくても正しい。
_DOING_TWO = re.compile(r"[うくぐすつぬぶむるただ](?:二人|ふたり|2人|２人)$")
_THEY = re.compile(r"^(?:We|They)(?P<verb>'re|'ve|'ll)?(?= )")
_THEY_FORMS = {None: "", "'re": " are", "'ve": " have", "'ll": ""}
_SNIFF = re.compile("(?:匂い|臭い|におい|香り)を(?:嗅|か[ぐいぎ])")


# 数を書いていない主語は、1 人か 1 匹として頼まれている。Women や Horses のままだと、何人も何頭も映る。
# 右は、指示の語、英語の複数形と単数形、their の代わり。鳥や蝶のように、群れで映すことの多い物は入れない。
_ONE_SUBJECTS = (("女性|女の人", "women", "a woman", "her"), ("男性|男の人", "men", "a man", "his"), ("少女|女の子", "girls", "a girl", "her"),
                 ("少年|男の子", "boys", "a boy", "his"), ("子ども|子供|こども", "children", "a child", "their"), ("猫", "cats", "a cat", "its"),
                 ("犬", "dogs", "a dog", "its"), ("馬", "horses", "a horse", "its"), ("猿|サル", "monkeys", "a monkey", "its"),
                 ("クジラ|鯨", "whales", "a whale", "its"), ("ドラゴン|竜|龍", "dragons", "a dragon", "its"), ("亀|カメ", "turtles", "a turtle", "its"),
                 ("騎士", "knights", "a knight", "his"), ("兵士", "soldiers", "a soldier", "his"), ("忍者", "ninjas", "a ninja", "his"),
                 ("魔女", "witches", "a witch", "her"), ("ロボット", "robots", "a robot", "its"), ("ウサギ|うさぎ|兎", "rabbits", "a rabbit", "its"),
                 ("熊|クマ", "bears", "a bear", "its"), ("狼|オオカミ", "wolves", "a wolf", "its"), ("侍|サムライ", "samurai", "a samurai", "his"),
                 ("宇宙飛行士", "astronauts", "an astronaut", "his"), ("車", "cars", "a car", "its"),
                 ("子犬", "puppies", "a puppy", "its"), ("子猫", "kittens", "a kitten", "its"))
_LOOKS = r"(?:(?:black|white|red|blue|green|golden|silver|brown|gr[ae]y|small|little|big|large|giant|huge|old|young|beautiful|cute|lone|stray) ){1,2}"
_ONE_FORMS = {"are": "is", "were": "was", "have": "has", "do": "does", "go": "goes"}
# 形を変えない語（助動詞と、よく出る過去形）
_AS_IS = re.compile(r"(?:will|can|may|must|would|could|should|might|had|did|ran|fell|sat|stood|went|came|saw|took|held|rode|flew|swam|sang|ate|drank|threw|"
                    r"\w+ed|\w+ing|(?!fly)\w+ly|\w+'\w+|who|that|of|in|on|at|with|and|from|to|by)$", re.I)
_ONE_PARTS = "back|face|mouth|nose|head|neck|tail|mantle|mane"  # 1 人か 1 匹に 1 つの物
_MANY = re.compile("たち|達|ら(?=[がはも])|々|同士|大勢|複数|何[人匹頭]|群れ|みんな|全員|[二三四五六七八九十百千数2-9２-９][人匹頭羽名]|ふたり|どちらも|それぞれ|互い|たくさん|多く|いっぱい|行き交|行きかう|並[ぶんび]|渋滞|次々|続々|あふれ|溢れ|ずらり|混雑|集ま")


def _one_with(look, one):
    """a cat に、色や大きさの語 look を添える。"""
    look = (look or "").lower()
    return ("an " if look[0] in "aeiou" else "a ") + look + one.split(" ", 1)[1] if look else one


def one_subject(source, translated):
    """数を書いていない主語が複数形に訳されたとき、1 人か 1 匹の文に直す。"""
    # 「公園で猫が顔を洗う」は、In the park, cats ... や Cats in the park ... にもなる
    if where := re.match(r"(?P<where>(?:in|on|at) (?:the|an?) [a-z ]{1,30}), (?P<rest>.+)$", translated, re.I | re.S):
        told = one_subject(source, where["rest"][0].upper() + where["rest"][1:])
        return translated if told.lower() == where["rest"].lower() else f"{where['where']}, {told[0].lower()}{told[1:]}"
    # 「銀の鎧を着た騎士」のような、動作の無い呼び名
    name = re.fullmatch(rf"(?:the )?(?P<look>{_LOOKS})?(?P<many>[a-z]+)(?P<rest>(?: (?:in|of|with|from|on|at|by|[a-z]+ing)\b.*)?\.?)", translated, re.I | re.S)
    if name and not _MANY.search(source):
        for thing, many, one, own in _ONE_SUBJECTS:
            if name["many"].lower() == many != "samurai" and re.search(rf"(?:{thing})$", source):
                one = _one_with(name["look"], one)
                return one[0].upper() + one[1:] + re.sub(r"\btheir\b", own, name["rest"])
    start = re.match(rf"(?P<the>the )?(?P<look>{_LOOKS})?(?P<many>[a-z]+)(?P<spot> (?:in|on|at) the [a-z]+)? (?P<verb>[a-z']+)", translated, re.I)
    if not start or _MANY.search(source):
        return translated
    for thing, many, one, own in _ONE_SUBJECTS:
        if start["many"].lower() != many or not re.match(rf"(?:[^、。はを]{{1,16}}で)?(?:[^、。がはをにで]*[^一-鿿ァ-ヶ、。がはをにで])?[黒白赤子老]?(?:{thing})[がは]", source):
            continue
        verb = start["verb"]
        if many == "samurai" and re.search("(?:[^s]s|ed|ing)$", verb):
            return translated  # 単数と複数が同じ語。The samurai walks は、もう 1 人
        if verb.lower() in _ONE_FORMS:
            verb = _ONE_FORMS[verb.lower()]
        elif not _AS_IS.match(verb):
            verb = (verb[:-1] + "ies" if re.search("[^aeiou]y$", verb) else verb + ("es" if re.search("(?:s|sh|ch|x|z|o)$", verb) else "s"))
        rest = re.sub(rf"\btheir (?P<part>{_ONE_PARTS})s\b", rf"{own} \g<part>", translated[start.end():])
        one = _one_with(start["look"], one)
        return one[0].upper() + one[1:] + (start["spot"] or "") + " " + verb + re.sub(r"\btheir\b", own, rest)
    return translated


_BEAST = re.compile(r"(?:恐竜|ティラノサウルス|怪獣|モンスター|怪物|ドラゴン|竜|ライオン|獅子|虎|トラ|熊|クマ|鬼)[^、。犬狼]{0,12}[吠吼]え")


# 食べ物を焼く動作。burn は焦がす絵、肉の bake は窯の絵になる。
_GRILLED = re.compile("(?:肉|ステーキ|魚|サンマ|さんま|ソーセージ|焼き鳥|焼きそば|ハンバーグ)(?:[をが](?:[^、。をが]{0,8}[でにくら]|(?:ジュージュー|じゅうじゅう)と?)?焼|がグリル)")
_FRIED = re.compile("(?:目玉焼き|卵焼き|玉子焼き|卵)を(?:[^、。をが]{0,8}[でにくら]|(?:ジュージュー|じゅうじゅう)と?)?焼")
_BAKED = re.compile("(?:(?<!フライ)パン|ケーキ|クッキー|ピザ|マフィン|パイ|お菓子)[をが](?:[^、。をが]{0,8}[でにくら]|(?:ジュージュー|じゅうじゅう)と?)?焼")


def _cooked(translated, verb):
    ing, past = {"grill": ("grilling", "grilled"), "fry": ("frying", "fried"), "bake": ("baking", "baked")}[verb]
    third = "fries" if verb == "fry" else verb + "s"

    def said(found):
        form = {"s": third, "es": third, "ing": ing, "ed": past, "t": past, "d": past}.get(found[1] or "", verb)
        return form[0].upper() + form[1:] if found[0][0].isupper() else form
    words = "burn(s|ing|ed|t)?" if verb == "bake" else "(?:burn(?=s|ing|ed|t|\\b)|bak(?=es|ing|ed)|bake(?!r))(s|es|ing|ed|t)?"
    return re.sub(rf"\b{words}\b", said, translated, flags=re.IGNORECASE)


def small_slips(source, translated):
    """訳の決まった癖を直す。恐竜の吠える声を bark（犬の声）に、1 人の踊りを A girl dance に、名前だけの指示を He's a cool guy にする。"""
    if _BEAST.search(source):
        translated = re.sub(r"\bbark(?=s|ed|ing|\b)", "roar", translated)
    if re.search("が[^、。が]{0,8}踊る", source):
        translated = re.sub(r"^(An? (?:[a-z\-]+ ){1,3})dance(?=$|[,.]| (?:in|on|at|under|with)\b)", r"\1dances", translated)
    if re.search("を(?:[^、。を]{0,6})?(?:なで|撫で)", source):  # licks、picks になる
        translated = re.sub(r"\b(?:lick|pick|rub{1,2}|strok|touch|chew|sniff|brush)(s|es|e|ed|ing)?\b(?: on)?(?= (?:(?:a|an|the|his|her|its|their)\b[^,.]{0,24}? )?heads?\b)",
                            lambda found: ("Pat" if found[0][0].isupper() else "pat") + {"s": "s", "es": "s", "ed": "ted", "ing": "ting"}.get(found[1], ""), translated, flags=re.I)
        translated = re.sub(r"(heads?) on it\b", r"\1", translated)
    if "別れ" in source:  # 別れるは、交際をやめる（break up）ことに訳される。画面に映るのは、手を振る様子
        translated = re.sub(r"\b(break|broke)(s?) up with\b", lambda found: ("wave" + found[2] if found[1] == "break" else "waved") + " goodbye to", translated)
    if not re.search("あなた|君の|きみの", source):
        translated = re.sub(r"\bYour (?=(?:mother|father|mom|dad|grandmother|grandfather)\b)", "The ", translated)
    if "生地" in source and re.search("こね|捏ね", source):
        translated = re.sub(r"\btwist(s|ing|ed)?(?= (?:the |a |some )?(?:bread )?dough)", lambda found: "knead" + (found[1] or ""), translated)
    if "オーブン" in source:
        translated = re.sub(r"\bburns in the oven\b", "bakes in the oven", translated)
    if "ドリブル" in source:
        translated = re.sub(r"\bdriv(e|es|ing) (?:the |a )?basketballs?\b", r"dribbl\1 a basketball", translated)
    if "交換" in source:  # 指輪の交換は replace（取り替え）になる
        translated = re.sub(r"\breplac(e|es|ed|ing)\b(?= (?:the |their |a )?(?:wedding )?rings?\b)", r"exchang\1", translated)
        translated = re.sub(r"\b(exchang(?:e|es|ed|ing)) (?:the|a|their) ring\b", r"\1 rings", translated)
    if "ポンポン" in source:  # pontoon（浮き橋）になる
        translated = re.sub(r"\bpon+t?[ao]?o?on(s?)\b|\bpompon(s?)\b", "pom-poms", translated, flags=re.I)
        translated = re.sub(r"\ban? ((?:[a-z]+ )?pom-poms)", r"\1", translated)
    if not re.search("焦|燃|焼き?[尽払失却]", source):
        verb = next((verb for verb, asked in (("fry", _FRIED), ("grill", _GRILLED), ("bake", _BAKED)) if asked.search(source)), "")
        translated = _cooked(translated, verb) if verb else translated
    if "鉄板" in source:
        translated = re.sub(r"\b(on|with|in) (a |the )?(hot )?iron\b(?! (?:plate|griddle))",
                            lambda found: f"{found[1]} {found[2] or 'a '}{found[3] or 'hot '}iron griddle", translated)
        translated = re.sub(r"\bironboard\b", "iron griddle", translated)
    if re.search("首を(?:横に|縦に|大きく)?振", source):
        translated = re.sub(r"\b(sh[ao]ok|shak(?:es?|ing)|nod(?:s|ded|ding)?)( (?:his|her|their|the)) neck\b", r"\1\2 head", translated)
    if not re.search("彼|彼女|[これそあ]れ", source):
        translated = re.sub(r"^(?:He|She|It|That|This)(?:'s| is) (an?) (?=[a-z \-]+\.?$)", lambda found: found[1] + " ", translated)
    return translated


def picture_words(source, translated):
    """訳した 1 単位のうち、絵が頼んだ物と違ってしまう語を、原文を見て直す。

    「手を振る」が shake her hand だと握手の絵、「花火を見る二人」が The two だと人でない物（熊、犬）の絵になる。
    「カフェで話す二人」は We'll talk と訳され、このあと主語が落ちるので、人が二人いることが絵に伝わらない。
    「アニメ風」の animated や cartoon-style は、アニメではなく海外の漫画の絵になる。
    「滝」の The falls は、滝の絵にならない。
    「フライパン」は fried bread、「ブランコ」は swinger、「花の匂いをかぐ」は smells of flowers（花の匂いがする）になる。
    """
    if "髪" in source:  # 黒髪の姫は black-headed princess になる
        translated = re.sub(r"\b(black|white|red|blond|blonde|golden|silver|brown|blue|pink|green|dark|gr[ae]y)-headed\b", r"\1-haired", translated, flags=re.IGNORECASE)
    if _WAVE.search(source) and "握手" not in source:
        translated = _SHAKE_HAND.sub(lambda match: _WAVE_FORMS[match["verb"].lower()], translated)
    if "アニメスタイル" in source and "カートゥーン" not in source and not _NO_ANIME.search(source):
        translated = re.sub(r"\bof animation(?=\W*$)", "of animation style", translated)
        translated = _ANIME_STYLE.sub(lambda match: f"anime{match['space']}style" if match["space"] else "anime", translated)
        translated = re.sub(r"\bof anime style\b", "in anime style", re.sub(r"\b([Aa]) (?=anime\b)", r"\1n ", translated), flags=re.IGNORECASE)
    if _ANIME.search(source) and not re.search("カートゥーン|漫画", source) and not _NO_ANIME.search(source):
        translated = re.sub(r"\b([Aa]) (?=anime\b)", r"\1n ", _CARTOON.sub("anime", translated))
    if "滝" in source and not re.search("waterfall", translated, re.IGNORECASE):
        translated = _FALLS_NOUN.sub(lambda match: match["the"] + "waterfall" + (f" {match['verb']}s" if match["verb"] else ""), translated)
    if "ブランコ" in source:
        translated = re.sub(r"\bswing(?:er|o)(?=s?\b)", "swing", translated, flags=re.IGNORECASE)
        translated = re.sub(r"\b(?:with|in|on|at) (?:the )?Branko\b", "on a swing", translated)
    if "フライパン" in source and "パン" not in source.replace("フライパン", ""):
        translated = re.sub(r"\b(?:(?:the|a|some) )?fried (?:bread|pan)\b", "a frying pan", translated, flags=re.IGNORECASE)
    if _SNIFF.search(source):
        translated = re.sub(r"(?<!the )(?<!a )\b(smell(?:s|ing)?) of\b", r"\1", translated)
    if "生地をこね" in source or "生地を捏ね" in source:
        translated = re.sub(r"\brub(?:bing|s)?\b", lambda match: match[0].lower().replace("rubb", "rub").replace("rub", "knead"), translated)
    translated = re.sub(r"\b(wash|brush|push|catch|watch|reach|teach|crash|splash)s\b", r"\1es", one_subject(source, translated))
    if re.search("おじいさん|おばあさん", source) and not re.search("私|僕|俺|ぼく|わたし|うちの", source):
        # 身内と書いていないのに、My grandfather になる
        translated = re.sub(r"\b(?P<my>My|my) grand(?P<who>father|mother)\b", lambda match: match["my"].replace("My", "An").replace("my", "an") + " old "
                            + ("man" if match["who"] == "father" else "woman"), translated)
    if re.search("おじさん|おばさん", source) and not re.search("私|僕|俺|ぼく|わたし|うちの|親戚", source):
        # 知らない人のことなのに、親の兄弟になる
        for kin, person in (("uncle", "man"), ("aunt", "woman")):
            translated = re.sub(rf"^{kin.title()}(?='s [a-z]+ing\b)", f"A middle-aged {person}", translated)
            translated = re.sub(rf"^{kin.title()}(?= )", f"A middle-aged {person}", translated)
            translated = re.sub(rf"\b(?P<an>[Aa])n? {kin}\b", rf"\g<an> middle-aged {person}", translated)
            translated = re.sub(rf"\b{kin}(?P<many>s?)\b", lambda found: "middle-aged " + (person.replace("an", "en") if found["many"] else person), translated, flags=re.I)
    if "たてがみ" in source:
        translated = re.sub(r"\bmantle", "mane", translated)
    if "馬に乗" in source and not _MANY.search(source):
        translated = re.sub(r"\bon horses\b", "on a horse", translated)
    if re.search("爪を(?:と|研)", source):
        translated = re.sub(r"\bbites?\b", "sharpens", translated)
    if source.endswith(_TWO):
        translated = _THE_TWO.sub("Two people", translated)
        if _DOING_TWO.search(source):
            translated = _TWO_DOING.sub("Two people", translated)
        if not _WRITTEN_PRONOUN.search(source) and not re.search(r"\b(?:two|couple|both|pair)\b", translated, re.IGNORECASE):
            translated = _THEY.sub(lambda match: "Two people" + _THEY_FORMS[match["verb"]], translated)
    return translated


def join_clauses(parts):
    """区切って訳した英文を、画像モデル向けに読点でつなぐ。"""
    cleaned = [part.strip().rstrip(".!?。 ").strip() for part in parts]
    return ", ".join(part for part in cleaned if part)


def beam_search(step, start, end, **options):
    """scored_beam_search のうち、列だけを返す。"""
    return scored_beam_search(step, start, end, **options)[1]


def scored_beam_search(step, start, end, *, beams=2, limit=128, length_penalty=1.0):
    """step(ids) が次の語の対数確率（1 次元）を返す。最も確からしい列（start と end を除く）を、(確からしさ, 列) で返す。

    1 語ずつ最も確からしい語だけを選ぶ方法では、最初の語を誤ると文の全体が外れる。
    候補を beams 本だけ残して比べる。
    """
    import numpy as np
    live, done = [(0.0, [start])], []
    for _ in range(limit):
        candidates = []
        for score, ids in live:
            logp = step(ids)
            for token in np.argsort(logp)[-beams:]:
                candidates.append((score + float(logp[token]), ids + [int(token)]))
        candidates.sort(key=lambda item: item[0], reverse=True)
        live = []
        for score, ids in candidates[:beams]:
            if ids[-1] == end:
                done.append((score / (len(ids) - 1) ** length_penalty, ids[1:-1]))
            else:
                live.append((score, ids))
        if not live or len(done) >= beams:
            break
    if not done:
        done = [(score / max(1, len(ids) - 1) ** length_penalty, ids[1:]) for score, ids in live]
    return max(done, key=lambda item: item[0])


@lru_cache(maxsize=1)
def _load_translator(weights, vocab_dir):
    """翻訳モデルを読む。読み込みに時間がかかるので、同じフォルダーなら 1 プロセスで 1 回だけにする。"""
    import onnxruntime as ort
    import sentencepiece as sp
    ort.disable_telemetry_events()
    vocab = json.loads((vocab_dir / "vocab.json").read_text(encoding="utf8"))
    tokens = {v: k for k, v in vocab.items()}
    source = sp.SentencePieceProcessor(model_proto=(vocab_dir / "source.spm").read_bytes())
    target = sp.SentencePieceProcessor(model_proto=(vocab_dir / "target.spm").read_bytes())
    files = translator_weights(weights) or _TRANSLATOR_WEIGHTS
    def session(kind):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        return ort.InferenceSession(str(weights / files[("encoder", "decoder").index(kind)]),
                                    options, providers=["CPUExecutionProvider"])
    return vocab, tokens, source, target, session("encoder"), session("decoder")


# 画風の「〜風」と読むと、タイムラプスにする話（going to have a time-lapse style）に訳される
_LAPSE = re.compile("(^|[、。\\s])タイムラプス風(?:に|で)?(?=$|[、。])")


def translate(text):
    if not _JAPANESE.search(text) and not _OFFICE_LADY.fullmatch(text.strip()):
        return text
    text = _LAPSE.sub(lambda found: found[1] + "タイムラプス", kana_names(mixed_words(text)))
    text = directed(before_a_look(look_last(text)))
    units = translation_units(text)
    if not units:
        pictures = picture_clauses(text)
        if pictures:
            return join_clauses(pictures)  # 絵文字だけの内容。絵文字だけの指示と同じく、訳さずに渡す
        # 設定の語と頼む言い方だけの指示。英語で書き直しても通らないので、足りない物を伝える。
        raise ValueError("絵の内容が書かれていません。何を映すかを書いてください（例: 猫が歩く 4秒）。")
    stage("日本語", "翻訳モデルを準備しています")
    import numpy as np
    vocab, tokens, source, target, encoder, decoder = _load_translator(*translator_assets())

    def readable(clause):
        # 絵文字など語彙に無いピースは捨てる。<unk> のまま渡すと、翻訳モデルが文の全体を取り違える。
        pieces = [p for p in source.encode(clause, out_type=str) if p in vocab]
        return pieces, "".join(pieces).replace("▁", " ").strip()  # ▁ は SentencePiece が使う空白の印

    def decode(prepared):
        # 句点で終える。句点が無いと、翻訳モデルが文の途中と読み、短い句を指示に無い長い文に伸ばす。
        # 漢字だけの単位は 1 つの語で、文ではない。句点を足すと、読みをそのまま英字にすることがある（雪山 が Yukiyama になる）。
        score, translated = run(prepared if _KANJI_ONLY.fullmatch(prepared) else prepared + "。")
        # 「にぎやか。」は、終わりの「か」を翻訳モデルが問いかけと読むことがある。疑問文になったときだけ、「だ」で言い切って訳し直す。
        if translated.endswith("?") and _SUBJECT.search(prepared) and _STATE_END.search(prepared):
            score, translated = run(prepared + "だ。")
        return score, translated

    def sunflower(prepared):
        """「ひまわり」のある単位の訳。2 つの書き方で訳し、花の名前が残った物のうち、確からしい方を選ぶ。

        「太陽花」のままだと「迷路」や「着ぐるみ」が、よく知られた花の名前だと「看板の店」や「きれい」が、別の語になる。
        """
        # 「太陽花を描く画家」は、画家が消えて Painting sunflowers になる。「の絵」があると残る。
        score, text = decode(prepared.replace("太陽花を描", "太陽花の絵を描"))
        text = re.sub(r"\b(?:solar|sun)[ \-]flower", "sunflower", text, flags=re.IGNORECASE)
        if "太陽" not in prepared.replace("太陽花", "") and "ソーラー" not in prepared:
            text = re.sub(r"\bsolar\b", "sunflower", text, flags=re.IGNORECASE)  # solar garden、solar oil
        found = [(score, text)]
        if "チューリップ" not in prepared:
            score, text = decode(prepared.replace("太陽花", "チューリップ"))
            found.append((score, re.sub("tulip", "sunflower", text.replace("Tulip", "Sunflower"), flags=re.IGNORECASE)))
        return max(found, key=lambda item: ("sunflower" in item[1].lower(), item[0]))[1]

    def rapeseed(prepared):
        """「菜の花」のある単位の訳。そのままだと vegetable や Nanaka になるので、よく知られた花の名前で訳して戻す。

        置き換える花は、原文に無い物を選ぶ。どちらもあるときは、置き換えずに訳す。
        """
        flower, english = "チューリップ", "tulip"
        if flower in prepared:
            # rose は「昇った」の訳でもある。バラや、上へ動く物が原文にあるときは、見分けられないので置き換えない
            flower, english = ("菜の花", None) if _ROSE.search(prepared) else ("バラ", "rose")
        prepared = prepared.replace("菜の花", flower)
        text = sunflower(prepared) if "太陽花" in prepared else decode(prepared)[1]
        if not english:
            return text
        if _RISING.search(prepared) and not re.search(r"\b(?:sun\w*|moon\w*|dawn)\b", text, re.IGNORECASE):
            return decode(prepared.replace(flower, "菜の花"))[1]  # 花の名前を直すと、朝日が消えて花畑が昇る文になる
        text = re.sub(rf"\b{english}(?= flower)", "rapeseed", text, flags=re.IGNORECASE)
        return re.sub(rf"\b{english}(?=s?\b)", "rapeseed flower", text, flags=re.IGNORECASE)

    def run(sentence):
        pieces = readable(sentence)[0]
        if len(pieces) > 480:
            raise ValueError("日本語の指示を短くしてください。")
        ids = np.array([[vocab[p] for p in pieces] + [vocab["</s>"]]], dtype=np.int64)
        mask = np.ones_like(ids)
        hidden = encoder.run(None, {"input_ids": ids, "attention_mask": mask})[0]
        def step(prefix):
            logits = decoder.run(["logits"], {"input_ids": np.array([prefix], dtype=np.int64),
                                 "encoder_attention_mask": mask, "encoder_hidden_states": hidden})[0][0, -1]
            logits = logits.astype(np.float64)
            logits[vocab["<pad>"]] = -np.inf
            peak = logits.max()
            return logits - (peak + np.log(np.exp(logits - peak).sum()))
        score, result = scored_beam_search(step, vocab["<pad>"], vocab["</s>"])
        return score, target.decode([tokens[i] for i in result]).strip()

    def one(unit):
        fixed, known = fixed_words(unit), readable(unit)[1]
        if not known and not fixed:
            return ""  # 空の入力を訳すと、指示に無い文が出る
        # 動作の表は、句をつないだあとの単位で引く。句ごとに引くと「少女が振り向き、微笑む」が主語と切れる。
        fixed = fixed or fixed_words(known) or motion(known)
        if fixed:
            return fixed
        prepared = plain_words(style_suffix(unit))
        known_things, names = lend(prepared)
        known_things = now(known_things)  # 〜して で終わる文は、済んだこと（cut the vegetables）に訳される
        if "菜の花" in prepared:
            translated = rapeseed(known_things)
        elif "太陽花" in prepared:
            translated = sunflower(known_things)
        else:
            translated = decode(known_things)[1]
        # 種類の名前（茶トラ）は、よく知られた物（猫）の文のうちに、1 匹の文に直す
        translated = give_back(one_subject(known_things, happening_now(translated)), names)
        translated = picture_words(prepared, translated)
        translated = small_slips(prepared, translated)
        if not _MINE.search(prepared):  # 「バイクが走る」は My bike runs、「おじさん」は My uncle と訳される
            translated = re.sub(r"\b([Mm])y\b", lambda found: "The" if found[1] == "M" else "the", translated)
        translated = restore_ascii(prepared, repair_spelling(prepared, translated, vocab), translated)
        return translated if _WRITTEN_PRONOUN.search(prepared) else shown(prepared, drop_pronoun(translated))

    translated = join_clauses(fixed or one(unit) for unit, fixed in units)
    if not translated:
        raise ValueError(UNTRANSLATED)
    translated = join_clauses((translated, *missing_words("。".join(unit for unit, _ in units), translated)))
    stage("英訳", translated)
    return translated


def turbo_model(image_input=False):
    import torch
    from diffusers import StableDiffusionPipeline
    stage("SD-Turbo", "画像生成モデルを準備しています")
    local = os.environ.get("MOVIEMAKER_TURBO")
    if not local:
        local = model_dir(TURBO, ["model_index.json", "scheduler/scheduler_config.json",
                                 "tokenizer/vocab.json", "tokenizer/merges.txt", "tokenizer/tokenizer_config.json",
                                 "tokenizer/special_tokens_map.json", "text_encoder/config.json", "unet/config.json",
                                 "vae/config.json", "text_encoder/model.fp16.safetensors",
                                 "unet/diffusion_pytorch_model.fp16.safetensors",
                                 "vae/diffusion_pytorch_model.fp16.safetensors"])
    _load_translator.cache_clear()  # 訳し終えた翻訳モデル（約 700 MB）を、絵の重みを読む前に手放す
    cuda = torch.cuda.is_available()
    device = "cuda" if cuda else "cpu"
    dtype = torch.float16 if cuda else torch.float32
    if image_input:
        from diffusers import StableDiffusionImg2ImgPipeline
        pipeline = StableDiffusionImg2ImgPipeline
    else:
        pipeline = StableDiffusionPipeline
    options = dict(local_files_only=True, use_safetensors=True, torch_dtype=dtype,
                   variant="fp16" if (Path(local) / "vae/diffusion_pytorch_model.fp16.safetensors").exists() else None)
    if parts := light_parts(Path(local)):
        options.update(turbo_parts(Path(local), *parts, device, dtype))
    pipe = pipeline.from_pretrained(local, **options)
    pipe.set_progress_bar_config(disable=True)
    pipe.to(device)
    return pipe, device, dtype


def light_parts(folder):
    """文を読む部品と絵を描く部品の、重みのファイル。どちらかが 1 つのファイルでないフォルダー（自分で用意した物）なら None。"""
    found = [next((path for end in (".light", ".fp16", "") if (path := folder / f"{name}{end}.safetensors").is_file()), None)
             for name in ("text_encoder/model", "unet/diffusion_pytorch_model")]
    return found if all(found) else None


def turbo_parts(folder, text, unet, device, dtype):
    """メモリーの大半を占める 2 つの部品を、重みを小さいまま持つ形で作る。残りは diffusers が読む。"""
    from accelerate import init_empty_weights
    from diffusers import UNet2DConditionModel
    from transformers import CLIPTextConfig, CLIPTextModel
    try:
        from light_model import load
    except ImportError:
        from moviemaker.light_model import load
    with init_empty_weights():
        reader = CLIPTextModel(CLIPTextConfig.from_pretrained(folder / "text_encoder"))
        painter = UNet2DConditionModel.from_config(UNet2DConditionModel.load_config(folder / "unet"))
    return dict(text_encoder=load(reader, text, device, dtype), unet=load(painter, unet, device, dtype))


def drop_reader(pipe):
    """文を数値に変え終えた部品を捨てる。絵を描く間は使わず、残すと、メモリーの少ない PC で足りなくなる。"""
    pipe.text_encoder = None
    gc.collect()  # 部品の中の参照が輪になっていて、手を放しただけではメモリーが戻らない


def turbo_size(size):
    """SD-Turbo が初めに描く寸法。学習した大きさ（512）より小さく描くと、人や動物の形が崩れるので、下書きでも縮めない。

    画面の表示にも使うため、ここで torch を読み込まない。"""
    scale = 512 / max(size)
    return tuple(round(side * scale / 8) * 8 for side in size)


REFINE_LONG, REFINE_AREA = 1024, 1024 * 576
# 描き直すときに戻すノイズの段（0〜999）。小さいと元の絵の崩れが残り、大きいと構図が変わる。
# 初めの描き直しは、構図だけを残して、手足や顔の形を整える。次は、細部を足す。
REDRAW_STEP, REFINE_STEP = 600, 250
DRAWING_LIKE = "最初の場面の絵を見本にして、下絵を描いています"


def turbo_refined_size(size, draft=False):
    """描き直しか超解像のあとの寸法。どちらもしないとき（下書き、小さい出力）は turbo_size と同じ。画面の表示にも使う。"""
    if draft or max(size) <= 512:
        return turbo_size(size)
    scale = min(1, REFINE_LONG / max(size), math.sqrt(REFINE_AREA / (size[0] * size[1])))
    return tuple(int(side * scale / 8) * 8 for side in size)


def keep_colors(image, original):
    """image の細部を残したまま、大まかな色と明るさを original に合わせる。描き足すと、色が少し薄くなるため。"""
    import numpy as np
    from PIL import Image, ImageFilter
    blur = ImageFilter.GaussianBlur(max(image.size) / 42)
    drawn, now, before = (np.asarray(picture, dtype=np.float32) for picture in
                          (image, image.filter(blur), original.filter(blur)))
    return Image.fromarray((drawn + before - now).clip(0, 255).round().astype(np.uint8))


def redraws(small, large):
    """small で描いた下絵を large の絵に仕上げるまでの、描き直す寸法とノイズの段。

    初めから大きく描くと、人や犬が 2 つに増えやすい。小さく描いた構図を残して描き直せば、増えずに形が整う。
    """
    if tuple(small) == tuple(large):
        return []
    middle = tuple(int(side * .75 / 8) * 8 for side in large)
    if max(middle) <= max(small):
        return [(large, REDRAW_STEP)]
    return [(middle, REDRAW_STEP), (large, REFINE_STEP)]


def turbo_refine(pipe, embed, image, size, noise, step=REFINE_STEP):
    """小さく描いた絵を拡大し、ノイズを足して描き直す。輪郭と細部が、拡大だけのときより出る。"""
    from PIL import Image, ImageFilter
    scale = pipe.vae.config.scaling_factor
    enlarged = image.convert("RGB").resize(size, Image.Resampling.LANCZOS)
    pixels = pipe.image_processor.preprocess(enlarged)
    clean = pipe.vae.encode(pixels.to(noise.device, noise.dtype)).latent_dist.mode() * scale
    keep = float(pipe.scheduler.alphas_cumprod[step])
    noisy = math.sqrt(keep) * clean + math.sqrt(1 - keep) * noise
    predicted = pipe.unet(noisy, step, encoder_hidden_states=embed).sample
    clean = (noisy - math.sqrt(1 - keep) * predicted) / math.sqrt(keep)
    decoded = pipe.vae.decode(clean / scale).sample
    if not bool(decoded.isfinite().all()):
        raise ArithmeticError("描き足した絵の値が壊れました。")
    redrawn = keep_colors(pipe.image_processor.postprocess(decoded)[0].convert("RGB"), enlarged)
    # 弱いノイズで描き直した絵は、輪郭が少し眠い。仕上げのときだけ、線と毛並みを軽く立てる。
    return redrawn.filter(ImageFilter.UnsharpMask(1.5, 80, 0)) if step == REFINE_STEP else redrawn


SHARPEN_UNAVAILABLE = ("超解像モデル（約 5 MB）を使えないため、{}×{} の絵をそのまま拡大して作ります。細部は少しぼやけます。"
                       "インターネットにつながる所で作り直すと、輪郭がはっきり出ます。")


REFINE_STOPPED = "メモリーが足りないなどの理由で描き直せないため、{}×{} の絵を拡大して作ります。"


def turbo_enlarger(small):
    """描き足せないときに、小さい絵の輪郭を保って拡大する関数。モデルを用意できなければ、知らせて None を返す。"""
    try:
        from portrait import enlarger
    except ImportError:
        from moviemaker.portrait import enlarger
    stage("SD-Turbo", "超解像モデル（約 5 MB）を準備しています")
    try:
        return enlarger("general", min(4, os.cpu_count() or 4))
    except Exception as exc:
        tell_unreachable(exc, SHARPEN_SOURCE)
        # 拡大の仕上がりだけの違いなので、作成は止めない。
        stage("AI作画", SHARPEN_UNAVAILABLE.format(*small))
        return None


# 絵の上端で、指示の代わりに読ませる語。人や動物の頭が上で切れるのを減らす。
# "background" や空の指示では、室内や舞台の上に森が現れることがあった。
HEADROOM_PROMPT = "plain background"
HEADROOM, HEADROOM_EDGE = .2, .08  # 語を替える高さ（絵の高さに対する割合）と、元の指示へ移る帯の幅
HEADROOM_AMOUNT = .5  # 替える強さ（0〜1）。1 にすると、上端に茶色のむらが出たり、背景の木が消えたりする
# 上端で別の語を読ませると、夜空、天井、照明、ゴール、風船のような、上にある物が消えたり、茶色のむらに替わったりする。
# そういう場面の語を並べる形だと、並べ忘れた場面で絵が悪くなる。昼の屋外か無地に近い場面の語だけを並べ、
# 英訳した指示がこの中の語だけで書かれ、頭のある物が居るときに限る。1 つでも知らない語があれば、指示のとおりに描く。
# 舞台、教室、夜の空、旗などを連れてくる語（singer、teacher、witch、knight など）は、入れない。語を足すときは、前と後の絵を見比べてからにする。
_HEADED = re.compile(
    r"(?:(?:wo)?m[ae]n|girls?|boys?|child(?:ren)?|kids?|persons?|people|lad(?:y|ies)|gentlem[ae]n|"
    r"(?:grand)?(?:fathers?|mothers?)|sisters?|brothers?|daughters?|sons?|couples?|samurai|players?|"
    r"dogs?|pupp(?:y|ies)|cats?|kittens?|horses?|giraffes?|deer|lions?|elephants?|rabbits?|cows?|sheep|goats?|zebras?)")
_OPEN_SCENE = re.compile(
    r"(?:an?|the|this|is|are|who|that|which|with|in|on|at|to|through|along|by|near|before|against|front|of|and|his|her|its|their|my|'s|"
    r"two|three|old|young|little|small|white|black|brown|gray|stand(?:s|ing)?|sit(?:s|ting)?|walk(?:s|ing)?|runs?|running|"
    r"rid(?:e|es|ing)|play(?:s|ing)?|kick(?:s|ing)?|eat(?:s|ing)?|hold(?:s|ing)?|wear(?:s|ing)|smil(?:e|es|ing)|"
    r"hair|suits?|dress|swords?|bicycles?|bikes?|soccer|baseball|balls?|guitars?|bench(?:es)?|grass|grasslands?|meadows?|lawn|fields?|"
    r"parks?|beach|ranch|farm|gardens?|sunflowers?|flowers?)")


def wants_headroom(prompt):
    """英訳した指示が、頭のある物の居る、昼の屋外か無地に近い場面だけを言っているか。読み切れなければ False。"""
    words = re.findall(r"'s\b|\w+", prompt.lower())
    heads = [word for word in words if _HEADED.fullmatch(word)]
    return bool(heads) and all(word in heads or _OPEN_SCENE.fullmatch(word) for word in words)


def headroom_weights(rows, columns):
    """絵の上の行ほど HEADROOM_PROMPT を効かせる割合（0〜HEADROOM_AMOUNT）。左上から横へ、画素の並びの順に返す。"""
    weights = [HEADROOM_AMOUNT * min(1, max(0, (HEADROOM - (row + .5) / rows) / HEADROOM_EDGE + .5)) for row in range(rows)]
    return [weight for weight in weights for _ in range(columns)]


@contextmanager
def headroom(unet, plain, width, height):
    """この中で描く間だけ、絵の上端には、指示に plain（HEADROOM_PROMPT の埋め込み）の読みを混ぜる。

    指示に構図の語を足すと、人が小さくなって消える絵が増える。上端で「人」の語の効きを弱めれば、
    頭はその下に収まり、残りの所は指示のとおりに描かれる。plain が None なら何もしない。"""
    import torch
    cache = {}

    def mix(module, args, kwargs, output):
        pixels = output.shape[1]
        if pixels not in cache:
            # U-Net の中は、縦横が 1/8、1/16、1/32、1/64（端数は切り上げ）。画素の数から、どの段かが決まる。
            shape = next((shape for shape in ((math.ceil(height / 8 / step), math.ceil(width / 8 / step)) for step in (1, 2, 4, 8))
                          if shape[0] * shape[1] == pixels), None)
            cache[pixels] = shape and torch.tensor(headroom_weights(*shape), device=output.device, dtype=output.dtype).reshape(1, pixels, 1)
        weights = cache[pixels]
        if weights is None:
            return output
        # forward を直に呼ぶと、この関数は呼ばれ直さない。
        other = module.forward(*args, **{**kwargs, "encoder_hidden_states": plain})
        return output + (other - output) * weights

    hooks = []
    try:
        if plain is not None:
            hooks += [module.register_forward_hook(mix, with_kwargs=True)
                      for name, module in unet.named_modules() if name.endswith(".attn2")]
        yield
    finally:
        for hook in hooks:
            hook.remove()


def turbo_picture(prompt, size, seed, draft=False, look=None):
    """1 枚の絵を描き、描き直すたびに、そこまでの絵を返す（最後の物がいちばん良い）。

    途中の絵も返すのは、メモリーの少ない PC で描き直しの途中に止まっても、それまでの絵で動画にできるようにするため。
    描き直せないときは、軽い超解像モデルで同じ寸法まで拡大する。

    look（見本の絵の、英語の文とシード）があれば、見本の下絵も描き、それを見ながら描いて、人と場所と画風をそろえる。"""
    import torch
    pipe, device, dtype = turbo_model()
    small, large = turbo_size(size), turbo_refined_size(size, draft)
    steps = redraws(small, large)

    def noise(shape, number, of=seed):
        return torch.randn((1, pipe.unet.config.in_channels, shape[1] // 8, shape[0] // 8),
                           generator=torch.Generator(device=device).manual_seed(of + number), device=device, dtype=dtype)

    def read(words):
        embed = pipe.encode_prompt(words, device, 1, False)[0]
        return embed, pipe.encode_prompt(HEADROOM_PROMPT, device, 1, False)[0] if wants_headroom(words) else None

    def draw(embed, plain, latents, **form):
        with headroom(pipe.unet, plain, *small):
            return pipe(prompt_embeds=embed, latents=latents, width=small[0], height=small[1],
                        generator=torch.Generator(device=device).manual_seed(seed),
                        num_inference_steps=1, guidance_scale=0.0, **form).images[0]

    with torch.inference_mode():
        embed, plain = read(prompt)
        sample = read(look[0]) if look else None
        drop_reader(pipe)
        stage("AI作画", DRAWING_LIKE if look else "下絵を描いています")
        if look:
            first, own = own_maker().noises(lambda number: noise(small, 0, number), look[1], seed)
            with own_maker().same_look(pipe.unet) as showing:
                showing(True)
                draw(*sample, first, output_type="latent")  # 見せるだけなので、絵には戻さない
                showing(False)
                image = draw(embed, plain, own)
        else:
            image = draw(embed, plain, noise(small, 0))
        yield image
        for number, (shape, step) in enumerate(steps, 1):
            stage("AI作画", f"絵を描き直しています（{number} / {len(steps)} 回目）")
            try:
                image = turbo_refine(pipe, embed, image, shape, noise(shape, number + 1), step)
            except Exception as exc:
                # GPU か主記憶のメモリー不足、壊れた値など。そこまでの絵があるので、作成は止めない。
                stage(LOGGED, f"描き直しを途中でやめました: {type(exc).__name__}: {exc}")
                stage("AI作画", REFINE_STOPPED.format(*image.size))
                if device == "cuda":
                    torch.cuda.empty_cache()
                break
            yield image
        if tuple(image.size) == tuple(large):
            return
        if enlarge := turbo_enlarger(image.size):
            try:
                image = enlarge(image, large)
            except Exception as exc:
                stage(LOGGED, f"超解像を使えませんでした: {type(exc).__name__}: {exc}")
                stage("AI作画", SHARPEN_UNAVAILABLE.format(*image.size))
            else:
                yield image


def fine_prompt(text):
    """「きれいな絵」に読ませる文。日本語のまま読めるので、長さや画面の比などの設定の言葉だけを外す。

    「うつむく」のような動作は日本語だけでは絵に出ず、「スイカ」は瓜になるので、動作と物の名前には英語を添える。"""
    if not _JAPANESE.search(text):
        return text
    words = "、".join(content_clauses(text)) or text
    actions = actions_in_english(words)
    # playing the taiko drum と taiko drum のように、動作に入っている名前は重ねない
    things = [thing for thing in things_in_english(words) if not any(thing in action for action in actions)]
    return f"{words} ({', '.join(things + actions)})" if things or actions else words


def fine_draw(config):
    """「きれいな絵」で 1 枚を描く。止まったときは、親が別の作り方で描き直すので、理由だけを残して終わる。"""
    try:
        import fine_picture
    except ImportError:
        from moviemaker import fine_picture
    import torch
    from PIL import Image
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    made = Path(config["folder"]) / "0000.png"
    whole = made.with_suffix(".whole")
    fine_picture.draw(config["words"], *config["drawn"], config["seed"], whole,
                      lambda done, text: stage(FINE_PROGRESS, [round(done, 4), text]), log=lambda text: stage(LOGGED, text),
                      look=(config["look_words"], config["look_seed"], config["look_weight"]) if config.get("look_words") else None, kept=config.get("kept"))
    with Image.open(whole) as image:
        if image.convert("L").getextrema()[1] < 4:
            raise ValueError(BLACK)
    whole.replace(made)
    stage("preview", 0)


def sample_in(config):
    """見本にする絵の、英語の文とシード。無ければ None。場面の指示より先に訳し、画面と記録に残る最後の「英訳」を、場面の物にする。"""
    return (translate(config["look"]), config["look_seed"]) if config.get("look") else None


def own_maker():
    """手持ちの画像モデルで描く部品（own_picture）。見本の見た目を写す所は、標準の絵も使う。"""
    try:
        import own_picture
    except ImportError:
        from moviemaker import own_picture
    return own_picture


def own_draw(config):
    """手持ちの画像モデルで 1 枚を描く。文を読む部品は英語だけを学習しているので、日本語の指示は訳してから渡す。"""
    import torch
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    look = sample_in(config)
    words = translate(config["prompt"])
    _load_translator.cache_clear()  # 訳し終えた翻訳モデルを、絵の重みを読む前に手放す
    folder = Path(config["folder"])
    image = own_maker().draw(config["checkpoint"], words, config["size"], config["seed"], folder / "own-config", stage,
                             fetching=FETCHING, enlarger=turbo_enlarger, look=look)
    if image.convert("L").getextrema()[1] < 4:
        raise ValueError(BLACK)
    made = max((int(left.stem) for left in folder.glob("[0-9]*.png")), default=0)
    stage("preview", save_picture(without_margins(image.convert("RGB")), folder, made))


VACE = "Wan-AI/Wan2.1-VACE-1.3B-diffusers"


def reference_image(path):
    from PIL import Image, ImageOps
    with Image.open(path, formats=["PNG", "JPEG", "WEBP"]) as source:
        image = ImageOps.exif_transpose(source).convert("RGBA")
        canvas = Image.new("RGB", image.size, "white")
        canvas.paste(image, mask=image.getchannel("A"))
        return canvas


def wan_size(size, reference):
    """Wan 2.1 / VACE に渡す生成の寸法。モデルの作り（VAE 8 × パッチ 2）から、縦横とも 16 の倍数に限られる。"""
    w, h = size
    if reference:
        # 足りない側だけ切り上げる。指定の寸法へは main が最後に合わせる（fit_frame）。
        return math.ceil(w / 16) * 16, math.ceil(h / 16) * 16
    return (832, 480) if w > h else (480, 832) if h > w else (624, 624)


def fit_frame(image, size):
    """作った絵を、縦横の比を変えずに size に合わせる。比が違う分は、はみ出す端を両側から同じだけ切る。

    モデルが作れる寸法は 16 の倍数などに限られ、頼まれた寸法と比が少し違う。そのまま縮めると、人や円がつぶれる。"""
    from PIL import Image, ImageOps
    return ImageOps.fit(image, tuple(size), method=Image.Resampling.LANCZOS)


# 配布元の例が使う「避ける物」の語のうち、崩れと止まった絵を避ける物だけ。
# 画風（paintings、style、Bright tones）と人数、後ろ歩きの語は、アニメや人混みの指示を打ち消すので入れない。
WAN_NEGATIVE = ("static, blurred details, subtitles, worst quality, low quality, JPEG compression residue, ugly, incomplete, "
                "extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, "
                "still picture, three legs")


def small_wan(pipe):
    """文章から作る Wan 2.1 の 1.3B かどうか。登録したフォルダーの、大きいモデルや Wan 2.2 と見分ける。"""
    transformer = getattr(getattr(pipe, "transformer", None), "config", None)
    vae = getattr(pipe.vae, "config", None)
    return getattr(transformer, "num_attention_heads", 0) == 12 and getattr(vae, "patch_size", None) is None


def wan_frames(prompt, size, count, seed, reference=None, context=None, anchor=False):
    import torch
    from diffusers import WanPipeline, AutoencoderKLWan
    options = {}
    pipeline = WanPipeline
    model = os.environ.get("MOVIEMAKER_WAN", WAN)
    if reference is not None or context:
        from diffusers import WanVACEPipeline
        pipeline = WanVACEPipeline
        model = os.environ.get("MOVIEMAKER_VACE", VACE)
        if reference:
            ref = reference_image(reference)
            prompt = "The character in the reference image. " + prompt
        prompt += ". Continuous motion, one uninterrupted shot."
    stage("Wan 2.1", f"{model} を準備しています")
    local_flag = ("MOVIEMAKER_WAN_LOCAL_ONLY" if pipeline is WanPipeline
                  else "MOVIEMAKER_VACE_LOCAL_ONLY")
    local = {"local_files_only": True} if os.environ.get(local_flag) == "1" else {}
    if model in HUB_REVISIONS:
        local["revision"] = HUB_REVISIONS[model]
    vae = AutoencoderKLWan.from_pretrained(model, subfolder="vae", torch_dtype=torch.float32,
                                           use_safetensors=True, **local)
    pipe = pipeline.from_pretrained(model, vae=vae, torch_dtype=torch.bfloat16,
                                    use_safetensors=True, **local)
    guidance = 5.
    if reference is None and not context and small_wan(pipe):
        # 配布元が 1.3B に勧める値。モデルに付いている設定（flow_shift 3.0）は、ほかの大きさと同じ物のままになっている。
        guidance = 6.
        pipe.scheduler = pipe.scheduler.from_config(pipe.scheduler.config, flow_shift=8.)
    pipe.enable_model_cpu_offload()
    # MOVIEMAKER_WAN には Wan 2.2 のモデルの場所も指定できるので、VAE の種類に合うタイル処理を選ぶ。
    try:
        from wan_idle import RETRY, TEXT_ON_CPU, enable_tiling, encode_on_cpu_when_full
    except ImportError:
        from moviemaker.wan_idle import RETRY, TEXT_ON_CPU, enable_tiling, encode_on_cpu_when_full
    encode_on_cpu_when_full(pipe, lambda: stage("動画生成", TEXT_ON_CPU))
    enable_tiling(pipe.vae, lambda: stage("動画生成", RETRY))
    pipe.set_progress_bar_config(disable=True)
    def step(_pipe, i, t, args):
        stage("動画生成", f"{i + 1} / 30 ステップ")
        return args
    width, height = wan_size(size, bool(reference))
    if reference:
        from reference_video import reference_conditions
        options = reference_conditions(ref,count,(width,height),anchor,size)
    if context:
        from reference_video import video_conditions
        options = video_conditions(context,count,(width,height))
    def draw(drawn):
        return pipe(prompt=prompt, negative_prompt=WAN_NEGATIVE, width=drawn[0], height=drawn[1],
                    num_frames=len(options["video"]) if context else count, guidance_scale=guidance,
                    num_inference_steps=30, generator=torch.Generator("cpu").manual_seed(seed),
                    callback_on_step_end=step, output_type="pil", **options).frames[0]
    if options:  # 参照の絵や前後の映像は、寸法に合わせて用意してある
        frames = draw((width, height))
    else:
        try:
            from wan_a14b import FULL_OTHER, shrinking
        except ImportError:
            from moviemaker.wan_a14b import FULL_OTHER, shrinking
        # 途中で止まると、部品が GPU に載ったまま残り、縮めても入らないので、降ろしてからやり直す
        frames = shrinking((width, height), draw, stage, lambda: pipe.maybe_free_model_hooks())
        if frames is None:
            raise ValueError(FULL_OTHER)
    yield from (frames[5:5+count] if context else frames)


def patiently(action):
    """ファイルの操作 action を行う。ほかのソフト（画面、ウイルス対策）が読んでいる間の失敗は、少し待ってやり直す。

    Windows では、読まれている間のファイルを、置き換えることも消すこともできない。"""
    for _ in range(9):
        try:
            return action()
        except PermissionError:
            time.sleep(.1)
    return action()


MARGIN = .15  # 帯とみなす太さの上限（絵の高さや幅に対する割合）


def without_margins(image):
    """絵の端に描かれた、白か黒の一色の帯を切り落とし、元の寸法に戻す。帯が無ければ、image をそのまま返す。

    アニメ風やイラストの指示では、モデルが紙の余白まで描くことがある。動画では、上や下に白い線が残って見える。"""
    import numpy
    from PIL import Image
    pixels = numpy.asarray(image.convert("L"), dtype=numpy.float32)

    def band(lines):
        """端から並べた行のうち、帯の太さ。"""
        most = int(len(lines) * MARGIN)
        means = lines[:most + 4].mean(1)
        plain = (lines[:most + 4].std(1) < 8) & ((means > 235) | (means < 12))
        wide = int(numpy.argmin(plain))
        if not 2 <= wide <= most:  # 続きすぎる物は、空や雪や夜
            return 0
        # 帯の外は、幅のほとんどで、急に別の色になる。だんだん変わる空や、白い背景の前の物は、帯ではない
        inside = lines[wide + 3]
        return wide + 2 if (abs(inside - means[wide - 1]) > 12).mean() > .6 and abs(inside - lines[wide - 2]).mean() > 20 else 0

    top, bottom, left, right = band(pixels), band(pixels[::-1]), band(pixels.T), band(pixels.T[::-1])
    if not top + bottom + left + right:
        return image
    width, height = image.size
    kept = min((width - left - right) / width, (height - top - bottom) / height)  # 縦横を同じ割合で切って、物の形を保つ
    x, y = max(0, left + (width * (1 - kept) - left - right) / 2), max(0, top + (height * (1 - kept) - top - bottom) / 2)
    return image.resize(image.size, Image.Resampling.LANCZOS, box=(x, y, min(width, x + width * kept), min(height, y + height * kept)))


def save_picture(image, folder, number):
    """絵を、番号の名前（0000.png など）で folder に書き、使った番号を返す。前の絵があれば置き換える。

    前の絵が読まれ続けて置き換えられなければ、次の番号で書く。親は、番号のいちばん大きい物を使う（ai_movie.newest_picture）。
    書いている途中で止まっても前の絵が残るように、別の名前で書き終えてから、名前を替える。"""
    def write():
        part = folder / f"{number:04d}.part"
        image.save(part, format="PNG")
        part.replace(part.with_suffix(".png"))
    try:
        patiently(write)
    except PermissionError:
        number += 1
        patiently(write)
    return number


TRANSLATED = "prompt.txt"  # 英語に直した指示だけを使う作り方（MiniMax H3）へ、訳を渡すファイル


def main(config):
    if config["engine"] == "translate":
        Path(config["folder"], TRANSLATED).write_text(translate(config["prompt"]), encoding="utf-8")
        return
    if config["engine"] == "lighting":
        from lighting import stabilize
        stabilize(config["folder"],config["count"],stage)
        return
    if config["engine"] == "portrait":
        from portrait import draw
        draw(config, stage)
        return
    if config["engine"] == "drawing":
        from drawing_worker import draw
        draw(config, stage)
        return
    if config["engine"] == "rife_check":
        # 本生成の前に補間モデルを取得・照合し、失敗なら長い生成を始めない。
        from key_motion import model_path
        stage("RIFE", "補間モデルを確認しています。")
        missing = False
        try:
            # 補間が無いと作成が止まる方式は、遅い回線でも取得できるように、返事を長く待つ。
            model_path(patient=not config.get("optional"))
        except Exception as exc:
            if not is_network_error(exc):
                raise
            tell_unreachable(exc)
            missing = True
        if missing and config.get("optional"):
            # 補間が無くても作れる方式は、止めずに親へ知らせる。親が作り方を切り替える。
            stage("rife_missing", "")
        elif missing:
            raise ValueError(RIFE_UNAVAILABLE)
        return
    if config["engine"] == "fine":
        fine_draw(config)
        return
    if config["engine"] == "own":
        own_draw(config)
        return
    if config["engine"] == "parallax":
        from parallax import draw
        prompt = config.get("prompt", "")
        draw(dict(config, falling=falling_asked(prompt), flowing=flowing_asked(prompt)), stage)
        return
    if config["engine"] == "rife":
        from key_motion import draw
        draw(config, stage)
        return
    import torch
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if config["engine"] in ("wan", "vace") and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        raise ValueError("Wan 2.1 には BF16 対応の NVIDIA GPU と CUDA 版 PyTorch が必要です。")
    if config["engine"] in ("wan14", "wan14i"):
        import wan_a14b
        wan_a14b.gpu()
    if config["engine"] == "vace_cpu":
        from types import SimpleNamespace
        from reference_video import encode, render
        folder = Path(config["folder"])
        if config["phase"] == "encode":
            stage("VACE CPU", "指示を解析しています。")
            if not config.get("context"):
                reference_image(config["reference"])
            prompt = translate(config["prompt"])
            encode(("Continuous motion. " if config.get("context") else "The character in the reference image. ") + prompt, folder / "prompt.safetensors")
        else:
            stage("VACE CPU", "資料絵を参照して動画を生成中")
            args = SimpleNamespace(anchor=config.get("anchor",False), image=config.get("reference"), context=config.get("context"), prompt=config["prompt"],
                                   frames=config["count"], seed=config["seed"], steps=22)
            render(args, folder, desktop_size=config["size"], progress=lambda msg: stage("VACE CPU", msg))
            stage("preview", 0)
        return
    look = sample_in(config)
    prompt = config["prompt"] if config["engine"]=="wan22" else translate(config["prompt"])
    size = config["size"]
    count = config["count"]
    if config["engine"] == "turbo":
        folder = Path(config["folder"])
        # GPU での作画をやめて描き直すとき、消せなかった絵が残ることがある。その番号から始めて、新しい絵をいちばん後ろにする。
        made = max((int(left.stem) for left in folder.glob("[0-9]*.png")), default=0)
        for image in turbo_picture(prompt, size, config["seed"], config["draft"], look):
            image = without_margins(image.convert("RGB"))
            if image.convert("L").getextrema()[1] < 4:
                raise ValueError(BLACK)
            made = save_picture(image, folder, made)
            stage("preview", made)
        stage("完了", "絵の描画が完了しました")
        return
    if config["engine"] == "ltx":
        from ltx_video import infer
        frames = infer(config,reference_image(config["reference"]),prompt,stage)
    elif config["engine"] == "wan22":
        from wan_idle import infer
        frames = infer(config,reference_image(config["reference"]),stage,translate)
    elif config["engine"] == "wan14":
        frames = wan_a14b.frames(os.environ.get("MOVIEMAKER_WAN14"), prompt, wan_size(size, False), count, config["seed"], stage)
    elif config["engine"] == "wan14i":
        from wan_idle import condition
        drawn = wan_size(size, True)
        frames = wan_a14b.frames(os.environ.get("MOVIEMAKER_WAN14_PICTURE"), prompt, drawn, count, config["seed"], stage,
                                 condition(reference_image(config["reference"]), drawn),
                                 condition(reference_image(config["ending"]), drawn) if config.get("ending") else None)
    elif config["engine"] == "vace":
        frames = wan_frames(prompt, size, count, config["seed"], config.get("reference"), config.get("context"), config.get("anchor",False))
    else:
        frames = wan_frames(prompt, size, count, config["seed"])
    from idle_review import sample_check, warning
    review = sample_check(config)
    for i, image in enumerate(frames):
        image = image.convert("RGB")
        if config["engine"] == "ltx":
            if image.size != tuple(size):
                raise ValueError("LTX の出力サイズが指定と一致しないため、拡縮せず停止しました。")
        else:
            image = fit_frame(image, size)
        if review and i < count-1:
            review.add(image, i)
        if image.convert("L").getextrema()[1] < 4:
            raise ValueError(BLACK)
        image.save(Path(config["folder"]) / f"{i:04d}.png")
        if i % 8 == 0:
            stage("preview", i)
    if review and review.failures:
        stage("要確認", warning(review, 16 if config["engine"] in ("vace", "wan14i") else 24))
    stage("完了", f"{count} 枚の描画が完了しました")


_NETWORK_ERRORS = {"ConnectionError", "ConnectTimeout", "ReadTimeout", "Timeout", "LocalEntryNotFoundError",
                   "OfflineModeIsEnabled", "MaxRetryError", "NewConnectionError", "NameResolutionError"}


RIFE_UNAVAILABLE = ("補間モデル（RIFE 4.22 Lite、約 19 MB）を取得できませんでした。"
                    "インターネットにつながっているかを確かめてから、もう一度試してください。")


def is_network_error(exc):
    """モデルを取得できなかった（オフライン、配布元に届かない）失敗かどうか。原因の連鎖もたどる。"""
    chain, seen = exc, set()
    while chain is not None and id(chain) not in seen:
        seen.add(id(chain))
        if type(chain).__name__ in _NETWORK_ERRORS:
            return True
        chain = chain.__cause__ or chain.__context__
    return False


def tell_unreachable(exc, source=""):
    """モデルの配布元につながらなかった失敗なら、このアプリに知らせる。アプリは、つなぎ方を替えられれば動かし直す。

    手元の物だけを使う設定のときと、つながったあとの失敗では知らせない。原因を伏せた例外（from None）の中も見ない。
    料金のかかる画像の依頼の失敗がそうで、動かし直すと、依頼を 2 度送ることになる。
    source は、無くても作れるモデルの配布元の名前。原因のあとに、空白で区切って付ける。
    """
    texts, names, seen = [], set(), set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        texts.append(str(exc))
        names.add(type(exc).__name__)
        exc = exc.__cause__ or (None if exc.__suppress_context__ else exc.__context__)
    if "OfflineModeIsEnabled" in names or not names & (
            _NETWORK_ERRORS - {"LocalEntryNotFoundError"} | {"URLError", "SSLError", "ProxyError"}):
        return
    refused = re.search(r"CERTIFICATE_VERIFY_FAILED|certificate verify failed|\[X509", "\n".join(texts), re.IGNORECASE)
    stage(NETWORK_FAILED, " ".join(filter(None, ("tls" if refused else "line", source))))


def _chain(exc):
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        yield exc
        exc = exc.__cause__ or exc.__context__


def tell_broken(exc):
    """原因の分からない失敗なら、このアプリに知らせる。アプリは、取得済みのモデルのファイルを照合する。

    壊れたファイルの失敗は、読み込む部品とその版ごとに文が違う（ただの Exception や、関係の無い AttributeError もある）。
    文を並べて見分けると漏れるので、通信、空き、メモリー、部品の不足のように原因の分かる物と、
    このアプリが日本語で理由を書いた物だけを除く。Windows が出す日本語の文は、理由を書いた物に数えない。
    重みの中身が空になると、読み込めても、できる絵が黒くなるか、訳文が空になる。
    モデルの壊れでも起きる失敗に日本語の文を付けるときは、例外に model_broken = True を付ける。付けないと、
    理由の分かった失敗に数えられ、照合も取り直しも始まらず、同じ所で止まり続ける。
    """
    explained = _JAPANESE.search(str(exc)) and not (isinstance(exc, OSError) and exc.errno)
    if getattr(exc, "model_broken", False) or str(exc) in (BLACK, UNTRANSLATED) or not explained and friendly_error(exc) is None:
        stage(MODEL_BROKEN, "")


def friendly_error(exc):
    """よくある失敗を、利用者が次に何をすればよいか分かる日本語にする。当てはまらなければ None。"""
    name = type(exc).__name__
    text = str(exc).lower()
    if name == "OutOfMemoryError" or "out of memory" in text:
        return ("GPU のメモリーが不足しました。秒数や画面サイズを小さくするか、"
                "ほかの GPU を使うアプリを閉じてから試してください。")
    if name == "MemoryError" or "not enough memory" in text or getattr(exc, "winerror", None) == 1455:
        return ("メモリーが足りず、AI の処理が止まりました。秒数や画面サイズを小さくするか、"
                "ほかのアプリを閉じてから試してください。")
    if isinstance(exc, OSError) and getattr(exc, "errno", None) == 28:
        return ("ディスクの空きが足りず、モデルや動画を保存できませんでした。"
                "不要なファイルを消して空きを作ってから、もう一度試してください。")
    if is_network_error(exc):
        return ("モデルをダウンロードできませんでした。インターネットにつながっているかを確かめてから、"
                "もう一度試してください。初回はモデルの取得に数 GB の通信が必要です。")
    if not _JAPANESE.search(str(exc)) and any(isinstance(one, (ImportError, SyntaxError)) for one in _chain(exc)):
        # 部品の読み込みの失敗は、別の英語の例外に包まれて届くことがある。日本語の文は、このアプリが理由を書いた物
        return ("AI 環境の部品が足りないか壊れています。ヘルプメニューの「はじめに・使い方…」から"
                "AI の準備をもう一度行ってください。")
    return None


def leave_trace():
    """起きた場所の全文を、標準エラーに残す。アプリは、これで部品の壊れを見分け、記録にも書く。

    画面に出す文だけを標準出力で渡すと、アプリからは、どこで止まったかが分からない。
    書けないこと（空きが無いなど）で、先に渡した文を失わせないように、知らせ終えたあとに呼ぶ。
    """
    import traceback
    try:
        traceback.print_exc()
    except OSError:
        pass


if __name__ == "__main__":
    try:
        main(json.loads(sys.stdin.buffer.readline()))
    except ModuleNotFoundError as exc:
        stage("エラー", f"AI 環境に {exc.name} がありません。ヘルプメニューの「はじめに・使い方…」から AI の準備をもう一度行ってください。")
        leave_trace()
        sys.exit(1)
    except Exception as exc:
        tell_unreachable(exc)
        tell_broken(exc)
        stage("エラー", friendly_error(exc) or str(exc)[:700] or type(exc).__name__)
        leave_trace()
        sys.exit(1)
