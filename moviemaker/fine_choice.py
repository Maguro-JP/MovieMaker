"""AI 作画の絵の作り方（きれいな絵、標準、下書き）を、この PC で選べるか、どれだけかかるか、何と伝えるかを決める。

画面、チャット、短編が同じ決まりと言葉を使うように、ここにまとめる。描く計算は fine_picture.py、取得は fine_model_store.py。
"""
import os
from pathlib import Path
import re

from . import fine_model_store, pc_memory
from .fine_picture import AREA, picture_size
from .model_paths import hub_folder

# 依頼の「作画」の値。保存済みの依頼にある値（1、4、前の版の 8）と重ならず、前の版でも読める範囲（1〜8）の物にする
DRAFT, STANDARD, FINE = 1, 4, 6
NAME = "きれいな絵"
OTHER = "標準（SD-Turbo）・速い"
INSTEAD = "標準の絵（SD-Turbo）で作ります。"
ABSENT = f"「{NAME}」のモデルがこの PC に無いため、{INSTEAD}ヘルプメニューの「モデル一覧…」で取得できます。"
BROKEN = f"「{NAME}」のモデルのファイルが壊れていたため、今回は{INSTEAD}ヘルプメニューの「モデル一覧…」で取得し直すと、また使えます。"
MEMORY = f"メモリーが足りず「{NAME}」を描けなかったため、今回は{INSTEAD}ほかのアプリを閉じて作り直すと、描けることがあります。"
STOPPED = f"「{NAME}」を最後まで描けなかったため、今回は{INSTEAD}原因は「ヘルプ」→「ログのディレクトリを開く」の moviemaker.log にあります。"
MADE = "標準の絵（SD-Turbo）で作りました。"
DONE = "絵ができました。カメラの動きを付けます。"

CAMERA_ONLY = "動くのはカメラだけで、人や物は動作をしません（指示に書いた海、湖、川、滝、雲は流れ、木の葉と草は揺れ、雪、雨、舞う花びらなどは降ります）。"

_WORK = 679  # 1 枚にかかる CPU の時間の合計（秒）
RECORD = "fine-picture.json"


def ready():
    """取得済みで、この PC で使えるか。"""
    if folder := os.environ.get(fine_model_store.KEY):  # 自分で用意した場所
        try:
            return not fine_model_store.unfit_reason() and all((Path(folder) / item.path).is_file() for item in fine_model_store._FILES)
        except OSError:
            return False
    return fine_model_store.ready(hub_folder())


def missing():
    """「きれいな絵」で描けない理由。描けるなら空。"""
    if ready():
        return ""
    reason = fine_model_store.unfit_reason()
    return f"「{NAME}」には 8 GB 以上のメモリーが要るため、{INSTEAD}" if reason else ABSENT


def seconds():
    """この PC で、1 枚にかかる時間の目安（秒）。描いたことがあれば、そのときの時間を使う。"""
    found = pc_memory.read(RECORD) or {}
    known = found.get("seconds")
    # 前と違う広さで描いた時間は、目安にならない
    if found.get("area") == AREA and type(known) in (int, float) and known > 0:
        return known
    return _WORK / max(1, min(8, (os.cpu_count() or 4) // 2))  # Windows が数えるのは、1 つの芯を 2 つに見せた数


_WORN = re.compile("服|衣|(?<![到密])着(?![いかきく陸地水])|脱[いぐ]|変身|ドレス|コート|スーツ|ワンピース|シャツ|セーター|パーカー|ジャケット|スカート|ズボン|マント|鎧|甲冑|ローブ|袴|"
                   "エプロン|パジャマ|マフラー|帽子")


def beside(look, scene):
    """場面の文 scene の後ろに足す一言と、見本を見る重み。

    見本は左隣に並べた絵として見せるので、見本の文 look にもいる人と動物を「左の絵と同じ」と言う。日本語で言うと、写真の場面でも、人がアニメの絵になる。"""
    from .story import ANIMAL, in_both
    names = in_both(look, scene)
    if not names:
        return "", 1  # 景色だけの場面に見本を強く見せると、見本の海や暗さが、次の森の場面にも残る
    changed = set(_WORN.findall(scene)) - set(_WORN.findall(look))  # 着替えた場面や、別の服を書いた場面
    same = "face and fur" if all(map(ANIMAL.search, names)) else "face and hair" if changed else "face, hair and clothes"
    return f" (the same {' and '.join(names)} with the same {same} as in the picture on the left)", 2


def minutes(pictures=1):
    """絵を描く時間の目安。pictures は、何枚分か（作り直す場面は、見本の計算も要るので 2 枚分）。"""
    return f"約 {max(1, round(seconds() * pictures / 60))} 分"


def drawn_size(size):
    """出力の寸法 size の動画のために描く、絵の寸法。遅い PC でも小さくしない。小さい絵では、人や動物の体の形が崩れやすい。"""
    return picture_size(*size)


def remember(spent, pictures=1):
    """描き終えた時間を、次の目安に使う。"""
    pc_memory.write(RECORD, {"area": AREA, "seconds": round(spent / pictures)})


def time_left(done, spent, pictures=1):
    """ここまで（0〜1）に spent 秒かかったときの、残りの秒数。

    描き始めは、ファイルを初めて読む時間が混ざって遅く見えるので、この PC の目安から始め、2 割進むまでに、測った速さへ移す。"""
    measured = min(1, done / .2)
    guess = seconds() * pictures
    pace = measured * spent / done + (1 - measured) * guess if done else guess
    return pace * (1 - done)


def size_text(size):
    """作画の寸法と、出力への引き伸ばしを示す文。"""
    drawn = drawn_size(size)
    area, target = drawn[0] * drawn[1], size[0] * size[1]
    change = " に拡大" if area < target else " に縮小" if area > target else ""
    return f"作画 {drawn[0]}×{drawn[1]} → 出力 {size[0]}×{size[1]}{change}"


def told(reason):
    """標準の絵に替えたときの知らせを、できあがったあとに出す文に直す。"""
    return reason.replace(INSTEAD, MADE)


def offer():
    """最初の動画のあとに、1 回だけ出す勧め。勧めない PC では空。"""
    if fine_model_store.unfit_reason() or ready():
        return ""
    return (f"顔や手足の形が崩れにくい「{NAME}」でも作れます。取得は約 {fine_model_store.TOTAL_BYTES / 1e9:.1f} GB で、"
            f"絵を描く時間は、この PC では{minutes()}が目安です。\n取得しなくても、これまでどおり作れます。あとからは、ヘルプの「モデル一覧…」で取得できます。")


# 1 枚の絵の中では表せない、体や乗り物の動作。名詞の中の字（歩道、食べ物など）は数えない
_ACTION = re.compile(
    r"歩[いくきけこ](?!方)|走(?:[っらりるろ]|行)|駆け|踊[っらるろ]|踊り(?!場|子)|跳[ねびんぶ]|飛[んぶ]|飛び(?!石|出す絵本|魚|地)|ジャンプ|ダンス|振り(?:向|返)|手を振|泳[いぎぐ]|蹴[っらりる]|"
    r"投げ|戦[うっ]|食べ(?!物|もの|放題)|飲[むん]|飲み(?!物|屋|もの|会)|登[っらりる]|立ち上が|抱きしめ|抱きつ|追いかけ|うなず|"
    r"(?:剣|刀|旗|バット|ラケット)を振|に乗[っらりる]|料理を(?:し|する|作)|(?:ピアノ|ギター|バイオリン|楽器|ドラム)を(?:弾|演奏|叩|たた)|"
    r"(?:サッカー|野球|テニス|バスケ\w*|スケート|スキー|サーフィン)を(?:し|する|や)|"
    r"\b(?:run|walk|danc|jump|swim|kick|throw|climb|chas|gallop|eat)(?:s|e|es|ing|ning|ming)?\b|\bfl(?:y|ies|ying)\b|\bwav(?:es|ing) (?:her|his|a) hand",
    re.I)


def action_note(prompt, gpu):
    """動作を頼む指示への案内。頼んでいなければ空。gpu は、この PC で動画モデルを使えるか。"""
    from .camera import wanted
    from .getting_started import MOVIE_NAMES, text_movie
    if not _ACTION.search(wanted(prompt)[1]):
        return ""
    return "この作り方では、" + CAMERA_ONLY + (
        f"動作まで動かすなら、生成モデルの「{MOVIE_NAMES[text_movie()]}」を選んでください。" if gpu else "動作まで動かす動画モデルには、NVIDIA の GPU が要ります。")
