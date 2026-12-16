"""絵（フレーム）の基本操作。絵は幅・高さ・RGB バイト列で持つ。"""
from __future__ import annotations

import math


class Frame:
    __slots__ = ("width", "height", "data")

    def __init__(self, width: int, height: int, data: bytes | bytearray):
        if width <= 0 or height <= 0:
            raise ValueError("大きさは正の数で指定してください")
        if len(data) != width * height * 3:
            raise ValueError("画素数が大きさと合いません")
        self.width = width
        self.height = height
        self.data = bytearray(data)

    def copy(self) -> "Frame":
        return Frame(self.width, self.height, bytes(self.data))

    def pixel(self, x: int, y: int) -> tuple[int, int, int]:
        if not (0 <= x < self.width and 0 <= y < self.height):
            raise IndexError(f"画素の範囲外です: ({x}, {y}) / {self.width}x{self.height}")
        i = (y * self.width + x) * 3
        d = self.data
        return d[i], d[i + 1], d[i + 2]

    def set_pixel(self, x: int, y: int, color: tuple[int, int, int]) -> None:
        if 0 <= x < self.width and 0 <= y < self.height:
            i = (y * self.width + x) * 3
            self.data[i:i + 3] = bytes(color)


def solid(width: int, height: int, color: tuple[int, int, int]) -> Frame:
    return Frame(width, height, bytes(color) * (width * height))


def sample(frame: Frame, fx: float, fy: float) -> tuple[float, float, float]:
    """双線形サンプリング。範囲外は端の画素に寄せる。"""
    w, h, d = frame.width, frame.height, frame.data
    fx = min(max(fx, 0.0), w - 1.0)
    fy = min(max(fy, 0.0), h - 1.0)
    x0, y0 = int(fx), int(fy)
    x1, y1 = min(x0 + 1, w - 1), min(y0 + 1, h - 1)
    tx, ty = fx - x0, fy - y0
    out = []
    for ch in range(3):
        top = d[(y0 * w + x0) * 3 + ch] * (1 - tx) + d[(y0 * w + x1) * 3 + ch] * tx
        bot = d[(y1 * w + x0) * 3 + ch] * (1 - tx) + d[(y1 * w + x1) * 3 + ch] * tx
        out.append(top * (1 - ty) + bot * ty)
    return out[0], out[1], out[2]


RESAMPLES = ("auto", "lanczos", "bilinear")


def _lanczos(x: float) -> float:
    """Lanczos 核（a=3）。|x| >= 3 で 0、x=0 で 1。"""
    if x == 0.0:
        return 1.0
    if abs(x) >= 3.0:
        return 0.0
    px = math.pi * x
    return (math.sin(px) / px) * (math.sin(px / 3.0) / (px / 3.0))


def _axis_weights(src_len: int, dst_len: int, method: str):
    """1 軸分のリサンプルの重み。出力 index ごとに
    (入力 index の並び, 重みの並び) を返す。重みの合計は 1 にそろえる。

    bilinear は従来の resize と同じ式（中心合わせ・端は端の画素に
    寄せる）。lanczos は a=3 の核で、縮小側では核を scale 倍に
    広げる（Pillow と同じ考え方）。端ではみ出した分は端の画素へ
    重みを寄せてから正規化する。
    """
    scale = src_len / dst_len
    out = []
    if method == "bilinear":
        for i in range(dst_len):
            c = min(max((i + 0.5) * scale - 0.5, 0.0), src_len - 1.0)
            i0 = int(c)
            i1 = min(i0 + 1, src_len - 1)
            t = c - i0
            if i0 == i1:
                out.append(((i0,), (1.0,)))
            else:
                out.append(((i0, i1), (1.0 - t, t)))
        return out
    widen = max(1.0, scale)
    support = 3.0 * widen
    for i in range(dst_len):
        c = (i + 0.5) * scale - 0.5
        acc: dict[int, float] = {}
        total = 0.0
        for j in range(math.ceil(c - support), math.floor(c + support) + 1):
            wgt = _lanczos((c - j) / widen)
            if wgt == 0.0:
                continue
            jj = min(max(j, 0), src_len - 1)
            acc[jj] = acc.get(jj, 0.0) + wgt
            total += wgt
        items = sorted(acc.items())
        out.append((tuple(k for k, _ in items),
                    tuple(v / total for _, v in items)))
    return out


def _resample(frame: Frame, width: int, height: int,
              x_method: str, y_method: str) -> Frame:
    """軸ごとに方式を選べる分離型リサンプル。途中は float で保持し、
    丸めは最後に 1 回だけ（0〜255 に収めて四捨五入）。"""
    w, h, d = frame.width, frame.height, frame.data
    xw = _axis_weights(w, width, x_method)
    tmp = [0.0] * (width * h * 3)
    for y in range(h):
        src_base = y * w * 3
        dst_base = y * width * 3
        for x in range(width):
            idxs, ws = xw[x]
            r = g = b = 0.0
            for k, idx in enumerate(idxs):
                wgt = ws[k]
                i = src_base + idx * 3
                r += d[i] * wgt
                g += d[i + 1] * wgt
                b += d[i + 2] * wgt
            o = dst_base + x * 3
            tmp[o] = r
            tmp[o + 1] = g
            tmp[o + 2] = b
    yw = _axis_weights(h, height, y_method)
    acc = [0.0] * (width * height * 3)
    for y in range(height):
        idxs, ws = yw[y]
        dst_base = y * width * 3
        for k, idx in enumerate(idxs):
            wgt = ws[k]
            src_base = idx * width * 3
            for x in range(width * 3):
                acc[dst_base + x] += tmp[src_base + x] * wgt
    out = Frame(width, height, bytes(width * height * 3))
    od = out.data
    for i, v in enumerate(acc):
        od[i] = int(min(255.0, max(0.0, v)) + 0.5)
    return out


def resize(frame: Frame, width: int, height: int,
           resample: str = "auto") -> Frame:
    """大きさを変えた絵を返す。

    resample="auto"（既定）では、拡大する軸は LANCZOS、縮小する軸は
    従来の双線形を使う。拡大の方式は第23班の実測で LANCZOS が
    全条件で最も忠実だった（色絵・線画、2倍・3倍とも PSNR / SSIM で
    最上位。双線形は線画の線を最も薄くした）。縮小だけの場合は
    従来実装のまま（出力は従来とバイト単位で一致する）。
    "lanczos" / "bilinear" で両軸とも方式を固定できる。
    """
    if width <= 0 or height <= 0:
        raise ValueError("大きさは正の数で指定してください")
    if resample not in RESAMPLES:
        raise ValueError(
            f"リサンプルの方式が分かりません: {resample!r}"
            f"（使えるのは {' / '.join(RESAMPLES)} です）")
    if resample == "bilinear" or (
            resample == "auto"
            and width <= frame.width and height <= frame.height):
        return _resize_bilinear(frame, width, height)
    x_method = ("lanczos" if resample == "lanczos" or width > frame.width
                else "bilinear")
    y_method = ("lanczos" if resample == "lanczos" or height > frame.height
                else "bilinear")
    return _resample(frame, width, height, x_method, y_method)


def contain(frame: Frame, width: int, height: int) -> Frame:
    """縦横比を保ち、切り抜き・拡大せずに黒いキャンバスの中央へ配置する。"""
    if width <= 0 or height <= 0 or frame.width <= 0 or frame.height <= 0:
        raise ValueError("大きさは正の数で指定してください")
    # 同じ縮小率を両軸に適用。端数によるずれを最大 1 画素に限る。
    if frame.width > width or frame.height > height:
        if width * frame.height <= height * frame.width:
            w, h = width, max(1, round(frame.height * width / frame.width))
        else:
            w, h = max(1, round(frame.width * height / frame.height)), height
        frame = resize(frame, w, h)
    return pad_original(frame, width, height)


def pad_original(frame: Frame, width: int, height: int, *, edge: bool = False) -> Frame:
    """Copy the unscaled RGB original to the center; only paint outside it."""
    if (width < frame.width or height < frame.height or frame.width < 1 or frame.height < 1):
        raise ValueError("元画像は縮小・切り抜きしません。元画像全体が収まる大きさを指定してください。")
    if (frame.width, frame.height) == (width, height):
        return frame.copy()
    left, right = (width - frame.width) // 2, (width - frame.width + 1) // 2
    top = (height - frame.height) // 2
    row_bytes, output_stride = frame.width * 3, width * 3
    result = solid(width, height, (0, 0, 0))
    for y in range(frame.height):
        row = frame.data[y * row_bytes:(y + 1) * row_bytes]
        offset = (y + top) * output_stride
        if edge:
            result.data[offset:offset + output_stride] = row[:3] * left + row + row[-3:] * right
        else:
            offset += left * 3
            result.data[offset:offset + row_bytes] = row
    if edge:
        end = top + frame.height
        first = result.data[top * output_stride:(top + 1) * output_stride]
        last = result.data[(end - 1) * output_stride:end * output_stride]
        for y in range(top):
            result.data[y * output_stride:(y + 1) * output_stride] = first
        for y in range(end, height):
            result.data[y * output_stride:(y + 1) * output_stride] = last
    return result


def _resize_bilinear(frame: Frame, width: int, height: int) -> Frame:
    w, h, d = frame.width, frame.height, frame.data
    out = Frame(width, height, bytes(width * height * 3))
    od = out.data
    sx = w / width
    sy = h / height
    # sample() の浮動小数演算を、同じ式・同じ順序のままインライン化
    # した物。列と行の寄せ量は先に 1 回だけ求める。画素ごとの関数
    # 呼び出しとタプル化が無くなる分だけ速く、結果は従来と一致する
    # （実測: 320x240→160x120 で約 2.8 倍。出力バイト一致を確認済み）。
    cols = []
    for x in range(width):
        fx = (x + 0.5) * sx - 0.5
        fx = min(max(fx, 0.0), w - 1.0)
        x0 = int(fx)
        x1 = min(x0 + 1, w - 1)
        cols.append((x0, x1, fx - x0))
    rows = []
    for y in range(height):
        fy = (y + 0.5) * sy - 0.5
        fy = min(max(fy, 0.0), h - 1.0)
        y0 = int(fy)
        y1 = min(y0 + 1, h - 1)
        rows.append((y0, y1, fy - y0))
    for y in range(height):
        y0, y1, ty = rows[y]
        omt_y = 1 - ty
        base0 = y0 * w
        base1 = y1 * w
        i = y * width * 3
        for x in range(width):
            x0, x1, tx = cols[x]
            omt_x = 1 - tx
            i00 = (base0 + x0) * 3
            i01 = (base0 + x1) * 3
            i10 = (base1 + x0) * 3
            i11 = (base1 + x1) * 3
            for ch in range(3):
                top = d[i00 + ch] * omt_x + d[i01 + ch] * tx
                bot = d[i10 + ch] * omt_x + d[i11 + ch] * tx
                od[i + ch] = int(top * omt_y + bot * ty)
            i += 3
    return out


def zoom_crop(frame: Frame, scale: float, cx: float, cy: float) -> Frame:
    """中心 (cx, cy)（画素座標）まわりを scale 倍に拡大した絵を返す。

    scale=1 かつ中心が絵の中心なら、元の絵そのもの（コピー）を返す。
    """
    if scale <= 0:
        raise ValueError("scale は正の数で指定してください")
    w, h = frame.width, frame.height
    if scale == 1.0 and cx == w / 2 and cy == h / 2:
        return frame.copy()
    out = Frame(w, h, bytes(w * h * 3))
    for y in range(h):
        for x in range(w):
            fx = cx + (x - w / 2) / scale
            fy = cy + (y - h / 2) / scale
            r, g, b = sample(frame, fx, fy)
            i = (y * w + x) * 3
            out.data[i:i + 3] = bytes((int(r), int(g), int(b)))
    return out


def zoom_crop_fast(frame: Frame, scale: float, cx: float, cy: float) -> Frame:
    """zoom_crop と同じ計算を、列・行ごとのサンプリング量を先に求めて行う。

    zoom_crop は画素ごとに sample() を呼ぶため大きな絵では遅い
    （640x960 で約 7 秒）。ずらし量は列と行で共通なので、先に
    列ごと・行ごとの (始点, 終点, 小数部) を求めておけば、内側の
    計算は resize と同じ形になる。浮動小数の演算の順序は sample()
    と同じに保ってあり、結果は zoom_crop とバイト単位で一致する
    （試験で突き合わせている）。
    """
    if scale <= 0:
        raise ValueError("scale は正の数で指定してください")
    w, h, d = frame.width, frame.height, frame.data
    if scale == 1.0 and cx == w / 2 and cy == h / 2:
        return frame.copy()
    cols = []
    for x in range(w):
        fx = cx + (x - w / 2) / scale
        fx = min(max(fx, 0.0), w - 1.0)
        x0 = int(fx)
        x1 = min(x0 + 1, w - 1)
        cols.append((x0, x1, fx - x0))
    rows = []
    for y in range(h):
        fy = cy + (y - h / 2) / scale
        fy = min(max(fy, 0.0), h - 1.0)
        y0 = int(fy)
        y1 = min(y0 + 1, h - 1)
        rows.append((y0, y1, fy - y0))
    out = Frame(w, h, bytes(w * h * 3))
    od = out.data
    w3 = w * 3
    for y in range(h):
        y0, y1, ty = rows[y]
        omt_y = 1 - ty
        base0 = y0 * w
        base1 = y1 * w
        i = y * w * 3
        for x in range(w):
            x0, x1, tx = cols[x]
            omt_x = 1 - tx
            i00 = (base0 + x0) * 3
            i01 = (base0 + x1) * 3
            i10 = (base1 + x0) * 3
            i11 = (base1 + x1) * 3
            for ch in range(3):
                top = d[i00 + ch] * omt_x + d[i01 + ch] * tx
                bot = d[i10 + ch] * omt_x + d[i11 + ch] * tx
                od[i + ch] = int(top * omt_y + bot * ty)
            i += 3
    return out


def translate(frame: Frame, dx: int, dy: int,
              bg: tuple[int, int, int] = (255, 255, 255)) -> Frame:
    out = solid(frame.width, frame.height, bg)
    w, h, d = frame.width, frame.height, frame.data
    for y in range(h):
        sy = y - dy
        if not 0 <= sy < h:
            continue
        for x in range(w):
            sx = x - dx
            if 0 <= sx < w:
                si = (sy * w + sx) * 3
                di = (y * w + x) * 3
                out.data[di:di + 3] = d[si:si + 3]
    return out


def vertical_gradient(frame: Frame, top: tuple[int, int, int],
                      bottom: tuple[int, int, int], y0: int = 0, y1: int | None = None) -> None:
    h = frame.height if y1 is None else y1
    span = max(1, h - y0 - 1)
    for y in range(y0, h):
        t = (y - y0) / span
        color = tuple(int(top[c] * (1 - t) + bottom[c] * t) for c in range(3))
        row = bytes(color) * frame.width
        i = y * frame.width * 3
        frame.data[i:i + len(row)] = row


def fill_rect(frame: Frame, x0: int, y0: int, x1: int, y1: int,
              color: tuple[int, int, int]) -> None:
    for y in range(max(0, y0), min(frame.height, y1)):
        for x in range(max(0, x0), min(frame.width, x1)):
            frame.set_pixel(x, y, color)


def fill_circle(frame: Frame, cx: float, cy: float, r: float,
                color: tuple[int, int, int]) -> None:
    for y in range(int(cy - r), int(cy + r) + 1):
        for x in range(int(cx - r), int(cx + r) + 1):
            if (x - cx) ** 2 + (y - cy) ** 2 <= r * r:
                frame.set_pixel(x, y, color)


def mean_abs_diff(a: Frame, b: Frame) -> float:
    """2 枚の絵の平均絶対差（0〜255）。大きさが違うと ValueError。"""
    if a.width != b.width or a.height != b.height:
        raise ValueError("大きさの違う絵は比べられません")
    total = 0
    da, db = a.data, b.data
    for i in range(0, len(da), 3):
        total += abs(da[i] - db[i]) + abs(da[i + 1] - db[i + 1]) + abs(da[i + 2] - db[i + 2])
    return total / (a.width * a.height * 3)


def color_centroid(frame: Frame, target: tuple[int, int, int],
                   tolerance: int = 60) -> tuple[float, float] | None:
    """target に近い色の画素の重心。無ければ None。"""
    sx = sy = n = 0
    d = frame.data
    tr, tg, tb = target
    for y in range(frame.height):
        base = y * frame.width * 3
        for x in range(frame.width):
            i = base + x * 3
            if (abs(d[i] - tr) + abs(d[i + 1] - tg) + abs(d[i + 2] - tb)) <= tolerance:
                sx += x
                sy += y
                n += 1
    if n == 0:
        return None
    return sx / n, sy / n
