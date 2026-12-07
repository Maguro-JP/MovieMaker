"""崩れた生成キーフレームの数値検出（モデル不使用・標準ライブラリのみ）。

生成した絵 1 枚を数値指標だけで見て、`ok / suspect / broken` と
理由を返す。第21班の実測（runs/quality-tuning/broken-detect/）で
13 件の実物（正常 5・崩れ 8）を 13/13 で分けた検出器を、本体の
Frame でそのまま使える形に移した物。閾値と判定規則は実測側と
同一にしてある（根拠は同フォルダの REPORT.md）。

設計:
- 「豊かさ」指標（彩度・分散・色相エントロピー）はノイズ絵の方が
  高く出るため判定には使わない。使うのは「均一さ」指標と
  「要素の色の有無」だけ。
- block_cv: 16x16 ブロック分散の変動係数。構造のある絵は平らな
  部分と細かい部分が混ざり大きくなる（実測: 正常 2.0 以上 /
  崩れ 0.80 以下）。
- hf_ratio: 高周波エネルギーの比。ノイズ絵は全面に高周波があり
  高い（実測: 正常 0.0012 以下 / 崩れ 0.003 以上）。
- 要素チェック: 指示で名前の出た要素の色が、想定領域にあるか。
  プロファイル scenery は風景題材（空・草・赤いボール）向けの
  既定値で、閾値は PROFILES で変更可能。profile="none" で
  要素チェックなし。
- 色のキーフレーム専用。線画のような白地の単色絵は対象外
  （実測で suspect 止まりになる）。

使い方:
    from moviemaker.broken_detect import judge_frame, judge
    judge_frame(frame)          # Frame → {"verdict", "reasons", "metrics"}
    judge("keyframe.png")       # ファイル → 同上 + "file"
    python3 -m moviemaker.broken_detect [--profile scenery] 画像.png ...
"""
from __future__ import annotations

from .frames import Frame
from .pngcodec import read_png

# --- 閾値（2026-12-06 の実測 13 件からの分離点。根拠は REPORT.md） ---
WHITE_RATIO = 0.85      # これ以上白ければ「真っ白」
BLACK_RATIO = 0.85      # これ以上黒ければ「真っ黒」
FLAT_LUM_STD = 0.02     # 輝度のばらつきがこれ以下なら「無地」
BLOCK_CV_NOISE = 1.0    # これ未満は「構造が均一すぎる」
HF_RATIO_NOISE = 0.002  # これ超は「高周波が多すぎる」

PROFILES = {
    # 風景題材: 空（青・上部1/3）、草（緑・下部2/3）、赤いボール（赤・全体）
    "scenery": [
        {"name": "sky_blue_top", "min": 0.35},
        {"name": "green_low", "min": 0.30},
        {"name": "red_any", "min": 0.0005},
    ],
    "none": [],
}


def compute_metrics(frame: Frame) -> dict:
    """絵 1 枚の数値指標を返す。第21班の broken_detect.py と同じ定義。"""
    w, h = frame.width, frame.height
    data = frame.data
    npix = w * h
    third = max(h // 3, 1)

    nbw = w // 16
    nbh = h // 16
    blocks_ok = nbw > 0 and nbh > 0
    block_sum = [0.0] * (nbw * nbh) if blocks_ok else []
    block_sq = [0.0] * (nbw * nbh) if blocks_ok else []

    lum = [0.0] * npix
    white = black = 0
    blue_top = green_low = red_any = 0
    top_count = third * w
    lum_sum = 0.0
    lum_sq = 0.0
    i = 0  # 画素の通し番号
    for y in range(h):
        brow = (y >> 4) * nbw if blocks_ok and y < nbh * 16 else -1
        for x in range(w):
            j = i * 3
            r = data[j] / 255.0
            g = data[j + 1] / 255.0
            b = data[j + 2] / 255.0
            mx = r if r >= g else g
            if b > mx:
                mx = b
            mn = r if r <= g else g
            if b < mn:
                mn = b
            sat = (mx - mn) / mx if mx > 0 else 0.0
            v = 0.299 * r + 0.587 * g + 0.114 * b
            lum[i] = v
            lum_sum += v
            lum_sq += v * v
            if r > 0.96 and g > 0.96 and b > 0.96:
                white += 1
            if r < 0.04 and g < 0.04 and b < 0.04:
                black += 1
            if sat > 0.15:
                if b > r + 0.08 and b > g + 0.02 and i < top_count:
                    blue_top += 1
                if g > r + 0.05 and g > b + 0.02 and i >= top_count:
                    green_low += 1
            if sat > 0.25 and r > g + 0.15 and r > b + 0.15:
                red_any += 1
            if brow >= 0 and x < nbw * 16:
                bi = brow + (x >> 4)
                block_sum[bi] += v
                block_sq[bi] += v * v
            i += 1

    mean = lum_sum / npix
    var = lum_sq / npix - mean * mean
    lum_std = var ** 0.5 if var > 0 else 0.0

    # 高周波の比: 内側の画素について 3x3 平均との差を見る。
    hf_sq = 0.0
    gray_sq = 0.0
    count = 0
    if w >= 3 and h >= 3:
        for y in range(1, h - 1):
            row = y * w
            up = row - w
            dn = row + w
            for x in range(1, w - 1):
                c = lum[row + x]
                blur = (lum[up + x - 1] + lum[up + x] + lum[up + x + 1] +
                        lum[row + x - 1] + c + lum[row + x + 1] +
                        lum[dn + x - 1] + lum[dn + x] + lum[dn + x + 1]) / 9.0
                d = c - blur
                hf_sq += d * d
                gray_sq += c * c
                count += 1
    hf_ratio = (hf_sq / count) / max(gray_sq / count, 1e-9) if count else 0.0

    if blocks_ok:
        n = 256.0
        bvars = [block_sq[k] / n - (block_sum[k] / n) ** 2
                 for k in range(nbw * nbh)]
        bmean = sum(bvars) / len(bvars)
        bvar_mean = sum(v * v for v in bvars) / len(bvars)
        bstd = (bvar_mean - bmean * bmean) ** 0.5 \
            if bvar_mean > bmean * bmean else 0.0
        block_cv = bstd / max(bmean, 1e-9)
    else:
        block_cv = 0.0

    elements = {
        "sky_blue_top": blue_top / top_count,
        "green_low": green_low / (npix - top_count) if npix > top_count else 0.0,
        "red_any": red_any / npix,
    }
    return {
        "white_ratio": round(white / npix, 4),
        "black_ratio": round(black / npix, 4),
        "lum_std": round(lum_std, 4),
        "hf_ratio": round(hf_ratio, 4),
        "block_cv": round(block_cv, 3),
        "elements": {k: round(v, 5) for k, v in elements.items()},
    }


def judge_frame(frame: Frame, profile: str = "scenery") -> dict:
    """Frame を判定し {"verdict", "reasons", "metrics"} を返す。"""
    m = compute_metrics(frame)
    reasons = []
    hard = False
    if m["white_ratio"] >= WHITE_RATIO:
        reasons.append("blank_white")
        hard = True
    if m["black_ratio"] >= BLACK_RATIO:
        reasons.append("blank_black")
        hard = True
    if m["lum_std"] <= FLAT_LUM_STD:
        reasons.append("flat_no_content")
        hard = True
    low_structure = m["block_cv"] < BLOCK_CV_NOISE
    high_hf = m["hf_ratio"] > HF_RATIO_NOISE
    if low_structure and high_hf:
        reasons.append("noise_or_unstructured")
        hard = True
    elif low_structure or high_hf:
        reasons.append("suspect_structure" if low_structure else "suspect_hf")
    for spec in PROFILES.get(profile, []):
        if m["elements"][spec["name"]] < spec["min"]:
            reasons.append(f"missing_element:{spec['name']}")
            hard = True
    if hard:
        verdict = "broken"
    elif reasons:
        verdict = "suspect"
    else:
        verdict = "ok"
    return {"verdict": verdict, "reasons": reasons, "metrics": m}


def judge(path: str, profile: str = "scenery") -> dict:
    """PNG ファイルを判定する。judge_frame の結果に "file" を足して返す。"""
    w, h, rgb = read_png(path)
    result = judge_frame(Frame(w, h, rgb), profile)
    return {"file": path, **result}


def is_black_frame(frame: Frame) -> bool:
    """ほぼ全面が黒い絵かどうか（黒画素の割合が BLACK_RATIO 以上）。

    第7班の実測で、現行既定（連鎖 img2img・seed 連番・strength 0.45）
    の組み合わせが真っ黒なキーフレームを出す経路が確認されている。
    生成直後の門として使う軽い判定で、全面走査はせず画素を飛ばし
    読みする（割合の判定には十分な精度が出る）。
    """
    data = frame.data
    npix = frame.width * frame.height
    step = max(1, npix // 20000)  # 最大でも約 2 万画素だけ見る
    black = seen = 0
    for i in range(0, npix, step):
        j = i * 3
        if data[j] < 11 and data[j + 1] < 11 and data[j + 2] < 11:
            black += 1
        seen += 1
    return seen > 0 and black / seen >= BLACK_RATIO


def main(argv=None):
    import argparse
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--profile", default="scenery",
                    choices=list(PROFILES.keys()))
    args = ap.parse_args(argv)
    for path in args.images:
        print(json.dumps(judge(path, args.profile), ensure_ascii=False))


if __name__ == "__main__":
    main()
