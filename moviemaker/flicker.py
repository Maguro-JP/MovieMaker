"""ちらつき補正: フレーム平均のゲイン補正（時間方向の明るさの微振動を抑える）。

生成系の動画では、フレームごとの平均の明るさが周期的に微振動する
「ちらつき」が出る（精度・第11班の実測: 実モデル補完の動画で全体輝度
RMS 1.99、手続き型では 0.015）。対策として実測で効いたのが、空間方向
には一切触らないゲイン補正:

- 各フレームのチャンネル別平均を求める。
- 平均の系列を移動平均（窓 13 フレーム ≒ 0.54 秒 @24fps）で滑らかに
  した物を「あるべき明るさ」の目標とする。
- フレームごとに目標／実測の比を全画素へ掛ける。

空間方向は無加工なので輪郭は鈍らない（実測: 全体・色のちらつき
−50〜−64%、鮮明度は −1.2%〜+0.6% で再エンコード誤差の範囲）。
時間ブレンド（前後のフレームとの混合）も局所の振動には効くが鮮明度が
−5.7〜−9.7% 落ちるため、既定には採らない。

計算は第11班の検証コード（numpy）と同じ式で、標準ライブラリだけで
書いてある。掛け算はチャンネル別の 256 段ルックアップ表に落とすので、
大きなフレームでも画素ごとのループは回らない。

留保（第11班の記録どおり）:
- 意図した明暗変化（ディゾルブ遷移など）を消さないよう、窓は場面の
  変化より十分短く保つこと。窓 13 はその前提の値。
- 補完フレーム自体のブロック破綻のような局所の崩れは、この補正では
  直らない（担当範囲外）。
"""
from __future__ import annotations

from .frames import Frame

# 補正の窓（フレーム数）と強さの既定。第11班の実測で「既定の後処理
# として推せる」とされた組み合わせ（窓 13、strength 1.0）。
DEFAULT_WINDOW = 13
DEFAULT_STRENGTH = 1.0


def channel_means(frame: Frame) -> tuple[float, float, float]:
    """フレームのチャンネル別平均（0〜255）。"""
    d = frame.data
    n = frame.width * frame.height
    return (sum(d[0::3]) / n, sum(d[1::3]) / n, sum(d[2::3]) / n)


def moving_average(values: list[float], win: int) -> list[float]:
    """端を端の値で埋める移動平均。第11班の物差しと同じ定義。

    系列が 3 未満なら、そのままのコピーを返す（目標＝実測になるので
    補正比は 1.0、つまり無補正と等しい）。
    """
    n = len(values)
    if n < 3:
        return list(values)
    if win < 1:
        raise ValueError("移動平均の窓は 1 以上で指定してください")
    pad = win // 2
    padded = [values[0]] * pad + list(values) + [values[-1]] * pad
    # 累積和で窓和を取る。出力は padded の先頭から n 個
    # （numpy の convolve(..., 'valid') の先頭 n 個と一致する）。
    csum = [0.0]
    for v in padded:
        csum.append(csum[-1] + v)
    return [(csum[i + win] - csum[i]) / win for i in range(n)]


def gain_ratios(means: list[tuple[float, float, float]],
                win: int = DEFAULT_WINDOW,
                strength: float = DEFAULT_STRENGTH
                ) -> list[tuple[float, float, float]]:
    """フレーム列のチャンネル別平均から、フレームごとの補正比を出す。

    平均がほぼ 0 のチャンネル（真っ黒な絵）は割り算が暴れるので
    比を 1.0 のままにする（第11班の検証コードと同じ扱い）。
    """
    if not 0.0 <= strength <= 1.0:
        raise ValueError("補正の強さは 0〜1 で指定してください")
    targets = [moving_average([m[c] for m in means], win) for c in range(3)]
    ratios: list[tuple[float, float, float]] = []
    for i, m in enumerate(means):
        row = []
        for c in range(3):
            if m[c] > 1e-6:
                r = targets[c][i] / m[c]
                row.append(1.0 + (r - 1.0) * strength)
            else:
                row.append(1.0)
        ratios.append((row[0], row[1], row[2]))
    return ratios


def _apply_ratio(frame: Frame, ratio: tuple[float, float, float]) -> Frame:
    """1 フレームにチャンネル別の比を掛けた新しいフレームを返す。"""
    if ratio == (1.0, 1.0, 1.0):
        return frame.copy()
    d = frame.data
    out = bytearray(len(d))
    for c in range(3):
        r = ratio[c]
        if r == 1.0:
            out[c::3] = d[c::3]
        else:
            table = bytes(min(255, int(v * r)) for v in range(256))
            out[c::3] = d[c::3].translate(table)
    return Frame(frame.width, frame.height, out)


def ratios_for_frames(frames: list[Frame],
                      win: int = DEFAULT_WINDOW,
                      strength: float = DEFAULT_STRENGTH
                      ) -> list[tuple[float, float, float]]:
    """フレーム列から補正比の列を求める（補正自体はしない）。"""
    return gain_ratios([channel_means(fr) for fr in frames],
                       win=win, strength=strength)


def apply_ratios(frames: list[Frame],
                 ratios: list[tuple[float, float, float]]) -> list[Frame]:
    """求めておいた補正比をフレーム列にかける。入力は壊さない。"""
    if len(frames) != len(ratios):
        raise ValueError("フレームと補正比の数が合いません")
    return [_apply_ratio(fr, r) for fr, r in zip(frames, ratios)]


def correct_frames(frames: list[Frame],
                   win: int = DEFAULT_WINDOW,
                   strength: float = DEFAULT_STRENGTH) -> list[Frame]:
    """フレーム列にゲイン補正をかけた新しい列を返す。入力は壊さない。

    フレームが 2 枚以下なら移動平均が恒等になるため、実質無補正の
    コピーが返る。
    """
    if not frames:
        return []
    return apply_ratios(frames, ratios_for_frames(frames, win=win,
                                                  strength=strength))
