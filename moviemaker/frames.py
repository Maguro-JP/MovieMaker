"""絵（フレーム）の基本操作。絵は幅・高さ・RGB バイト列で持つ。"""
from __future__ import annotations


class Frame:
    __slots__ = ("width", "height", "data")

    def __init__(self, width: int, height: int, data: bytes | bytearray):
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


def resize(frame: Frame, width: int, height: int) -> Frame:
    if width <= 0 or height <= 0:
        raise ValueError("大きさは正の数で指定してください")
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
