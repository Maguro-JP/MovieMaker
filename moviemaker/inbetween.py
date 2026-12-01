"""補完（中割り）。2 枚のキーフレームの間の絵を、動きを追って作る。

やり方はブロックマッチングによる動き推定＋動き補償ワープ:
1. 前の絵をブロックに切り、後の絵の中で一番似ている場所を探して
   ブロックごとの動きベクトルを得る。大きな動きに届くよう、
   まず縮小した絵で大域的に探し、元の大きさで詰める。
2. ベクトル場をならしてから、中間の時刻 t の絵の各画素を
   「前の絵では p - t*v にいた」「後の絵では p + (1-t)*v に行く」
   として両方からサンプリングし、距離で重み付けして混ぜる。

単なるクロスディゾルブ（同じ位置のまま透明度だけ変える）ではない。
動いている物は中間の位置に現れる。
"""
from __future__ import annotations

from .frames import Frame, resize, sample


def _gray(frame: Frame) -> bytes:
    d = frame.data
    out = bytearray(frame.width * frame.height)
    for i in range(frame.width * frame.height):
        j = i * 3
        out[i] = (d[j] * 299 + d[j + 1] * 587 + d[j + 2] * 114) // 1000
    return bytes(out)


def _match(ga: bytes, gb: bytes, w: int, h: int, block: int,
           rx: int, ry: int, step: int,
           init: list[tuple[int, int]] | None) -> tuple[int, int, list[tuple[int, int]]]:
    """init（無ければ原点）のまわりを探してベクトル場を作る。"""
    cols = (w + block - 1) // block
    rows = (h + block - 1) // block
    field: list[tuple[int, int]] = []
    for by in range(rows):
        for bx in range(cols):
            x0, y0 = bx * block, by * block
            x1, y1 = min(x0 + block, w), min(y0 + block, h)
            cx, cy = init[by * cols + bx] if init else (0, 0)
            best = None
            best_vec = (cx, cy)
            for ddy in range(-ry, ry + 1):
                dy = cy + ddy
                for ddx in range(-rx, rx + 1):
                    dx = cx + ddx
                    sad = 0
                    for y in range(y0, y1, step):
                        yy = y + dy
                        if not 0 <= yy < h:
                            sad += 255 * ((x1 - x0 + step - 1) // step)
                            continue
                        row_a = y * w
                        row_b = yy * w
                        for x in range(x0, x1, step):
                            xx = x + dx
                            if 0 <= xx < w:
                                sad += abs(ga[row_a + x] - gb[row_b + xx])
                            else:
                                sad += 255
                    cost = sad + (abs(dx - cx) + abs(dy - cy))
                    if best is None or cost < best:
                        best = cost
                        best_vec = (dx, dy)
            field.append(best_vec)
    return cols, rows, field


def _smooth(cols: int, rows: int, field: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """近傍の中央値でならす。平均だと背景の (0,0) に引かれて動きが縮む。"""
    out: list[tuple[int, int]] = []
    for by in range(rows):
        for bx in range(cols):
            xs: list[int] = []
            ys: list[int] = []
            for yy in range(max(0, by - 1), min(rows, by + 2)):
                for xx in range(max(0, bx - 1), min(cols, bx + 2)):
                    vx, vy = field[yy * cols + xx]
                    xs.append(vx)
                    ys.append(vy)
            xs.sort()
            ys.sort()
            out.append((xs[len(xs) // 2], ys[len(ys) // 2]))
    return out


def estimate_motion(a: Frame, b: Frame, block: int = 16, radius: int = 10,
                    step: int = 2) -> tuple[int, int, list[tuple[int, int]]]:
    """a から b への動きベクトル場を返す。(列数, 行数, [(dx, dy), ...])

    大きな動きに届くよう、縮小した絵から一段ずつ詰めるピラミッド方式。
    一番粗い段だけ画面いっぱいに探し、後の段は前の結果のまわりだけ探す。
    """
    if a.width != b.width or a.height != b.height:
        raise ValueError("大きさの違う絵の間は補完できません")
    w, h = a.width, a.height
    scales = [s for s in (8, 4, 2) if w // s >= 24 and h // s >= 18]
    field: list[tuple[int, int]] | None = None
    prev_scale = prev_block = 0
    prev_cols = prev_rows = 0
    for s in scales + [1]:
        cw, ch = w // s, h // s
        blk = block if s == 1 else 8
        ca, cb = (a, b) if s == 1 else (resize(a, cw, ch), resize(b, cw, ch))
        cols = (cw + blk - 1) // blk
        rows = (ch + blk - 1) // blk
        if field is None:
            init = None
            rx, ry, stp = cw, ch, 4
        else:
            init = []
            for by in range(rows):
                for bx in range(cols):
                    cx_full = (bx * blk + blk / 2) * s
                    cy_full = (by * blk + blk / 2) * s
                    pcx = min(prev_cols - 1, int(cx_full / prev_scale) // prev_block)
                    pcy = min(prev_rows - 1, int(cy_full / prev_scale) // prev_block)
                    vx, vy = field[pcy * prev_cols + pcx]
                    init.append((vx * prev_scale // s, vy * prev_scale // s))
            rx = ry = 6
            stp = step if s <= 2 else 3
        cols, rows, field = _match(_gray(ca), _gray(cb), cw, ch, blk,
                                   rx=rx, ry=ry, step=stp, init=init)
        prev_scale, prev_block, prev_cols, prev_rows = s, blk, cols, rows
    assert field is not None
    return cols, rows, _smooth(cols, rows, field)


def _mid_field(cols: int, rows: int, field_ab: list[tuple[int, int]],
               field_ba: list[tuple[int, int]], t: float, block: int,
               width: int, height: int) -> list[tuple[int, int]]:
    """中間時刻の絵の格子に載せ替えたベクトル場を作る。

    推定した場は a（または b）の格子に張り付いている。中間の絵で
    物体が来る位置のブロックへ、両方向の場からベクトルを運ぶ。
    """
    acc: list[list[int]] = [[0, 0, 0] for _ in range(cols * rows)]

    def put(cx: float, cy: float, vx: int, vy: int) -> None:
        bx = min(cols - 1, max(0, int(cx) // block))
        by = min(rows - 1, max(0, int(cy) // block))
        cell = acc[by * cols + bx]
        cell[0] += vx
        cell[1] += vy
        cell[2] += 1

    for by in range(rows):
        for bx in range(cols):
            cx, cy = bx * block + block / 2, by * block + block / 2
            vx, vy = field_ab[by * cols + bx]
            if vx or vy:
                put(cx + t * vx, cy + t * vy, vx, vy)
            wx, wy = field_ba[by * cols + bx]
            if wx or wy:
                # b から見たベクトル w は、時刻 t では b の位置 + (1-t)*w にある。
                put(cx + (1 - t) * wx, cy + (1 - t) * wy, -wx, -wy)
    field: list[tuple[int, int] | None] = [
        (c[0] // c[2], c[1] // c[2]) if c[2] else None for c in acc]
    # 穴は近傍から埋める（ベクトルの無い場所は静止として扱う）。
    for _ in range(cols + rows):
        if all(v is not None for v in field):
            break
        nxt = list(field)
        for by in range(rows):
            for bx in range(cols):
                if field[by * cols + bx] is not None:
                    continue
                near = [field[yy * cols + xx]
                        for yy in range(max(0, by - 1), min(rows, by + 2))
                        for xx in range(max(0, bx - 1), min(cols, bx + 2))
                        if field[yy * cols + xx] is not None]
                if near:
                    nxt[by * cols + bx] = (
                        sum(v[0] for v in near) // len(near),
                        sum(v[1] for v in near) // len(near))
        field = nxt
    return [v if v is not None else (0, 0) for v in field]


def interpolate(a: Frame, b: Frame, t: float,
                motion: tuple | None = None,
                block: int = 16) -> Frame:
    """時刻 t（0=a, 1=b）の中間の絵を 1 枚作る。"""
    if not 0.0 < t < 1.0:
        raise ValueError("t は 0 と 1 の間で指定してください")
    if a.width != b.width or a.height != b.height:
        raise ValueError("大きさの違う絵の間は補完できません")
    if motion is None:
        motion = (estimate_motion(a, b, block=block),
                  estimate_motion(b, a, block=block))
    (cols, rows, field_ab), (_c, _r, field_ba) = motion
    field = _mid_field(cols, rows, field_ab, field_ba, t, block,
                        a.width, a.height)
    w, h = a.width, a.height
    out = Frame(w, h, bytes(w * h * 3))
    od = out.data
    for y in range(h):
        brow = (y // block) * cols
        for x in range(w):
            dx, dy = field[brow + x // block]
            ar, ag, ab = sample(a, x - t * dx, y - t * dy)
            br, bg, bb = sample(b, x + (1 - t) * dx, y + (1 - t) * dy)
            i = (y * w + x) * 3
            od[i] = int(ar * (1 - t) + br * t)
            od[i + 1] = int(ag * (1 - t) + bg * t)
            od[i + 2] = int(ab * (1 - t) + bb * t)
    return out


def fill_segment(a: Frame, b: Frame, count: int,
                 block: int = 16) -> list[Frame]:
    """a と b の間に count 枚の補完フレームを作る（時刻順）。"""
    if count < 0:
        raise ValueError("補完の枚数は 0 以上で指定してください")
    if count == 0:
        return []
    motion = (estimate_motion(a, b, block=block),
              estimate_motion(b, a, block=block))
    return [interpolate(a, b, (i + 1) / (count + 1), motion, block)
            for i in range(count)]
