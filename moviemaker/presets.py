"""品質プリセット: 生成と書き出しの設定の組み合わせ。

利用者は「速さ」か「画の締まり」かを名前で選ぶ。数値の根拠:

- steps 12: 従来の軽い既定。スピード班の実測で生成 3 枚 510 秒
  （単独・SD v1.5・長辺 512）の設定。
- steps 25: quality-proof 班が「正式な設定」として採用した値
  （guidance 7.5 と対）。steps=4 の最軽量確認用より画が安定する。
- steps 35: 高画質側の暫定値（実測の裏付けは steps 25 まで。
  それより上は生成時間との引き換えが大きい）。
- crf 23: libx264 の既定（従来の _encode は無指定だった）。
- crf 18 / 14: 統合班の実測（同じフレーム列の書き出し比較、
  PROGRESS の精度・統合節）に基づく暫定値。

プリセットは「選んだときの出発点」で、--steps 等の個別指定が
あればそちらが優先する。

CRF の値はここが唯一の出どころ: pipeline.DEFAULT_CRF は既定
プリセットの CRF を引いて決まる。符号化側に別途数値を書くと
プリセットと食い違うので、CRF を変えるときはここを変える。
"""

PRESETS: dict[str, dict[str, int]] = {
    "fast": {"steps": 12, "crf": 23},
    "standard": {"steps": 25, "crf": 18},
    "high": {"steps": 35, "crf": 14},
}

DEFAULT_PRESET = "standard"


def preset_names() -> tuple[str, ...]:
    return tuple(PRESETS)


def resolve_preset(name: str) -> dict[str, int]:
    """プリセット名から設定の辞書を返す。未知の名前は理由つきで弾く。"""
    try:
        return dict(PRESETS[name])
    except KeyError:
        raise ValueError(
            f"品質プリセットが分かりません: {name!r}"
            f"（使えるのは {' / '.join(PRESETS)} です）") from None

# -- 題材プロファイル --------------------------------------------------
#
# 題材ごとの生成の既定（steps / 生成サイズ / guidance / ネガティブ）。
# 品質プリセットが「速さか画の締まりか」の軸なのに対し、こちらは
# 「何を描くか」の軸。題材の判定はしない（指示文を語表で見て自動で
# 切り替えることはしない）。呼び出し側が名前で選んだときだけ効き、
# 個別指定（--steps / --negative 等）があればそちらが優先する。
#
# person の数値の根拠は第19班の実走比較（ローカル SD v1.5・人物
# 題材・seed 41 で 5 設定を生成して目視比較。詳細は
# runs/quality-tuning/person/RESULTS.md）:
# - gen_long_side 768（生成 512x768）: 最大のレバー。344x512 では
#   通らなかった色の指示が通り、顔・髪・編み目の細部が一段上がる。
# - steps 25: 細部の溶けを一段減らす（12 では不足）。
# - 人物向けネガティブ必須: 顔と手の締まりが上がり、手が
#   「回避・溶かす」崩れから「ほぼ形になる」に変わる。
# - guidance 7.5: 既定。5.5 も実用域（色が落ち着き、表情が穏やかに
#   なる）だが、崩れの量は変わらないため既定は 7.5。
#
# プロンプトへの追加（品質タグ・作風タグ）はここには入れない。
# 第25班の実走（runs/quality-tuning/prompt-defaults/REPORT.md）で、
# 品質タグ（masterpiece, best quality）は既定で足しても効果が
# 確認できず、作風タグは構図と画風を変えてしまうため、どちらも
# 無条件の既定にはしない。指示文はそのままモデルへ渡す。

PERSON_NEGATIVE = (
    "deformed, disfigured, bad anatomy, extra fingers, fewer fingers, "
    "fused fingers, mutated hands, extra limbs, missing limbs, "
    "long neck, cross-eyed, asymmetric eyes, blurry, lowres, "
    "worst quality, low quality, jpeg artifacts, duplicate, "
    "morbid, mutilated")

SUBJECT_PROFILES: dict[str, dict] = {
    "person": {"steps": 25, "gen_long_side": 768, "guidance_scale": 7.5,
               "negative_prompt": PERSON_NEGATIVE},
}


def subject_profile_names() -> tuple[str, ...]:
    return tuple(SUBJECT_PROFILES)


def resolve_subject_profile(name: str) -> dict:
    """題材プロファイル名から設定の辞書を返す。未知の名前は理由つきで弾く。"""
    try:
        return dict(SUBJECT_PROFILES[name])
    except KeyError:
        raise ValueError(
            f"題材プロファイルが分かりません: {name!r}"
            f"（使えるのは {' / '.join(SUBJECT_PROFILES)} です）") from None
