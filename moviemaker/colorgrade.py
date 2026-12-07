"""色の一致。キーフレーム間で色味がずれる問題への対処を検証するモジュール。

補完フレームの全体の色統計（チャンネルごとの平均・標準偏差、あるいは
ヒストグラム）が、2 枚のキーフレームの統計を時刻 t で結んだ直線の
上を進むように補正する。補完の作り方（動き補完・ディゾルブ）自体は
変えず、出来たフレームの色だけを寄せるので、絵の内容には触らない。

- match_mean_std: 平均と標準偏差を目標に合わせる（Reinhard 方式の
  簡易版）。256 段の LUT で画素を変換する。
- match_histogram: 目標の累積分布（2 枚のキーフレームの CDF を t で
  混ぜた物）にヒストグラムを合わせる。強い方式で、効きすぎる場合は
  平均・標準偏差方式を使う。
- blend_linear: ディゾルブを線形光で行う版。sRGB のまま混ぜると
  中間フレームが暗く沈む（ガンマの谷）ため、線形化して混ぜて戻す。

どれも「補正後の全体統計がキーフレーム間の直線に乗る」ことを狙う。
キーフレームそのものは一切変えないので、区間の両端は元の絵のまま
着地する。
"""
from __future__ import annotations

import math

from .frames import Frame


_SQ = [i * i for i in range(256)]


def frame_stats(frame: Frame) -> tuple[tuple[float, float, float],
                                        tuple[float, float, float]]:
    """チャンネルごとの (平均, 標準偏差) を返す。"""
    d = frame.data
    n = frame.width * frame.height
    means = []
    stds = []
    for c in range(3):
        plane = d[c::3]
        mean = sum(plane) / n if n else 0.0
        var = (sum(map(_SQ.__getitem__, plane)) / n - mean * mean) if n else 0.0
        means.append(mean)
        stds.append(math.sqrt(var) if var > 0.0 else 0.0)
    return (means[0], means[1], means[2]), (stds[0], stds[1], stds[2])


def _apply_luts(frame: Frame, luts: list[bytes]) -> Frame:
    d = frame.data
    out = bytearray(len(d))
    for c in range(3):
        out[c::3] = d[c::3].translate(luts[c])
    return Frame(frame.width, frame.height, bytes(out))


def match_mean_std(frame: Frame,
                   target_mean: tuple[float, float, float],
                   target_std: tuple[float, float, float]) -> Frame:
    """全体の平均・標準偏差が目標になるようチャンネルごとに寄せる。"""
    mean, std = frame_stats(frame)
    luts: list[bytes] = []
    for c in range(3):
        src_std = std[c] if std[c] > 1e-6 else 1.0
        gain = target_std[c] / src_std
        lut = bytearray(256)
        for v in range(256):
            nv = (v - mean[c]) * gain + target_mean[c]
            lut[v] = 0 if nv < 0 else 255 if nv > 255 else int(round(nv))
        luts.append(bytes(lut))
    return _apply_luts(frame, luts)


def _cdf(frame: Frame) -> list[list[float]]:
    """チャンネルごとの累積分布（0..1）を返す。"""
    d = frame.data
    n = frame.width * frame.height
    cdfs: list[list[float]] = []
    for c in range(3):
        plane = d[c::3]
        hist = [plane.count(v) for v in range(256)]
        cdf = []
        acc = 0
        for count in hist:
            acc += count
            cdf.append(acc / n if n else 0.0)
        cdfs.append(cdf)
    return cdfs


def match_histogram(frame: Frame, cdf_a: list[list[float]],
                    cdf_b: list[list[float]], t: float) -> Frame:
    """目標 CDF（a と b の CDF を t で混合）にヒストグラムを合わせる。"""
    src_cdf = _cdf(frame)
    luts: list[bytes] = []
    for c in range(3):
        target = [(1.0 - t) * cdf_a[c][v] + t * cdf_b[c][v]
                  for v in range(256)]
        lut = bytearray(256)
        j = 0
        for v in range(256):
            p = src_cdf[c][v]
            while j < 255 and target[j] < p:
                j += 1
            lut[v] = j
        luts.append(bytes(lut))
    return _apply_luts(frame, luts)


def keyframe_cdfs(a: Frame, b: Frame) -> tuple[list[list[float]],
                                               list[list[float]]]:
    return _cdf(a), _cdf(b)


def stabilize(frames: list[Frame], a: Frame, b: Frame,
              method: str = "mean_std") -> list[Frame]:
    """補完フレーム列の色統計を、キーフレーム間の直線に乗せる。

    frames[i] の時刻は t=(i+1)/(len(frames)+1)（fill_segment 系と同じ
    約束）。method は "mean_std" か "histogram"。
    """
    count = len(frames)
    if count == 0:
        return []
    mean_a, std_a = frame_stats(a)
    mean_b, std_b = frame_stats(b)
    cdfs = keyframe_cdfs(a, b) if method == "histogram" else None
    out: list[Frame] = []
    for i, fr in enumerate(frames):
        t = (i + 1) / (count + 1)
        if method == "histogram":
            assert cdfs is not None
            out.append(match_histogram(fr, cdfs[0], cdfs[1], t))
        else:
            tm = tuple((1.0 - t) * mean_a[c] + t * mean_b[c]
                       for c in range(3))
            ts = tuple((1.0 - t) * std_a[c] + t * std_b[c]
                       for c in range(3))
            out.append(match_mean_std(fr, tm, ts))
    return out


# sRGB の線形化 LUT と、戻すための LUT（線形 0..1 を 4096 段で引く）。
def _srgb_to_linear() -> list[float]:
    out = []
    for v in range(256):
        s = v / 255.0
        out.append(s / 12.92 if s <= 0.04045
                   else ((s + 0.055) / 1.055) ** 2.4)
    return out


def _linear_to_srgb() -> list[int]:
    out = []
    for i in range(4097):
        lin = i / 4096.0
        s = (12.92 * lin if lin <= 0.0031308
             else 1.055 * lin ** (1.0 / 2.4) - 0.055)
        out.append(max(0, min(255, int(round(s * 255.0)))))
    return out


_TO_LINEAR = _srgb_to_linear()
_FROM_LINEAR = _linear_to_srgb()


def blend_linear(a: Frame, b: Frame, t: float) -> Frame:
    """線形光で混ぜるディゾルブ。sRGB のままの混合より中間が沈まない。"""
    da, db = a.data, b.data
    out = bytearray(len(da))
    keep = 1.0 - t
    for i in range(len(da)):
        lin = _TO_LINEAR[da[i]] * keep + _TO_LINEAR[db[i]] * t
        out[i] = _FROM_LINEAR[int(lin * 4096.0)]
    return Frame(a.width, a.height, bytes(out))
