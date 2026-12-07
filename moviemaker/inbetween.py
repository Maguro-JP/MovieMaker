"""補完（中割り）。2 枚のキーフレームの間の絵を、動きを追って作る。

やり方はブロックマッチングによる動き推定＋動き補償ワープ:
1. 前の絵をブロックに切り、後の絵の中で一番似ている場所を探して
   ブロックごとの動きベクトルを得る。大きな動きに届くよう、
   まず縮小した絵で大域的に探し、元の大きさで詰める。
   合い方の悪いブロックは、最後に広い範囲で探し直して詰め直す。
2. 前向きと後ろ向きのベクトルを突き合わせ、互いに打ち消し合う
   対応だけを信頼する。打ち消し合わない対応は、片側にしか無い
   （隠れた・現れた・形が変わった）場所の印として扱う。
3. 中間の時刻 t の絵の各ブロックについて、両側の対応がそろえば
   両方からサンプリングして混ぜ、片側しか対応が無ければ近い方の
   キーフレームだけから取る。対応の無い画素を両側から混ぜると
   薄い残像（二重像）になるため、混ぜるのは対応が確かな場所だけ。

単なるクロスディゾルブ（同じ位置のまま透明度だけ変える）ではない。
動いている物は中間の位置に現れる。

ただし、2 枚の絵に対応する内容がほとんど無い場合（線画と色絵の
ように絵柄自体が違う場合）は、ブロックマッチングが無理に対応を
作って絵を歪ませ、かえって壊れた中間フレームになる。その場合は
歪ませる補完ではなくディゾルブに切り替えるのが正しい
（fill_segment_auto が信頼度を測って自動で選ぶ）。
"""
from __future__ import annotations

from dataclasses import dataclass

from .frames import Frame, resize, sample

# ブロックの合い方（グレーの平均絶対差）がこれを超えたら対応を疑う。
ERR_MAX = 30.0
# 動き補完を信用する区間の目安。実測（2026-12-06、640x960 の
# AtelIer 工程画像と 320x240 の手続き場面で測定）:
#   手続き場面（ボールが転がる）: 信頼度 0.92・平均 err 0.06 → 補完が効く
#   線画→清書: 信頼度 0.56・平均 err 13.5 → ブロックの継ぎ目が見える
#   アタリ→線画: 信頼度 0.28・平均 err 12.9 → 壊れる
#   清書→下塗り: 信頼度 0.01・平均 err 60.2 → 対応がほぼ無い
# 継ぎ目が見えた 0.56 を下回る区間はディゾルブに回す。
RELIABLE_FRACTION_MIN = 0.6
# 最終段で合い方の悪いブロックを探し直す範囲と、その対象になる悪さ。
REFINE_RADIUS = 16
REFINE_ERR = 28.0


def _gray(frame: Frame) -> bytes:
    d = frame.data
    out = bytearray(frame.width * frame.height)
    for i in range(frame.width * frame.height):
        j = i * 3
        out[i] = (d[j] * 299 + d[j + 1] * 587 + d[j + 2] * 114) // 1000
    return bytes(out)


def _block_sad(ga: bytes, gb: bytes, w: int, h: int,
               x0: int, y0: int, x1: int, y1: int,
               dx: int, dy: int, step: int,
               limit: int | None = None) -> tuple[int, int]:
    """ブロックを (dx, dy) ずらした先との差の合計と、数えた画素数を返す。

    limit があれば、合計が limit 以上になった時点で打ち切って返す。
    呼び出し側は「現在の最良に勝てるか」の判定だけに使う。勝てる候補は
    合計が limit 未満のまま数え切るため、勝者の合計は従来どおり正確で、
    選ばれるベクトルも合い方も変わらない。
    """
    sad = 0
    n = 0
    if (0 <= y0 + dy and y1 - 1 + dy < h
            and 0 <= x0 + dx and x1 - 1 + dx < w):
        # ずらした先が全部内側に収まる候補では、画素ごとの範囲
        # チェックは常に真になるので省く（結果は同じ）。
        for y in range(y0, y1, step):
            row_a = y * w
            row_b = (y + dy) * w + dx
            for x in range(x0, x1, step):
                n += 1
                sad += abs(ga[row_a + x] - gb[row_b + x])
                if limit is not None and sad >= limit:
                    return sad, n
        return sad, n
    for y in range(y0, y1, step):
        yy = y + dy
        row_a = y * w
        row_b = yy * w
        for x in range(x0, x1, step):
            xx = x + dx
            n += 1
            if 0 <= yy < h and 0 <= xx < w:
                sad += abs(ga[row_a + x] - gb[row_b + xx])
            else:
                sad += 255
            if limit is not None and sad >= limit:
                return sad, n
    return sad, n


def _match(ga: bytes, gb: bytes, w: int, h: int, block: int,
           rx: int, ry: int, step: int,
           init: list[tuple[int, int]] | None,
           refine_radius: int = 0) -> tuple[int, int, list[tuple[int, int]], list[float]]:
    """init（無ければ原点）のまわりを探してベクトル場と合い方を作る。

    合い方（err）はブロックごとの平均絶対差。refine_radius > 0 のとき、
    合い方の悪いブロックだけベクトルのまわりを広く探し直す。
    """
    cols = (w + block - 1) // block
    rows = (h + block - 1) // block
    field: list[tuple[int, int]] = []
    errs: list[float] = []
    for by in range(rows):
        for bx in range(cols):
            x0, y0 = bx * block, by * block
            x1, y1 = min(x0 + block, w), min(y0 + block, h)
            cx, cy = init[by * cols + bx] if init else (0, 0)
            best = None
            best_vec = (cx, cy)
            best_sad = 0
            best_n = 1
            for ddy in range(-ry, ry + 1):
                dy = cy + ddy
                for ddx in range(-rx, rx + 1):
                    dx = cx + ddx
                    # 勝つには sad + 寄り罰 < best が要る。sad が
                    # best - 寄り罰 に達した候補は勝てないので打ち切る。
                    limit = (None if best is None else
                             best - (abs(dx - cx) + abs(dy - cy)))
                    sad, n = _block_sad(ga, gb, w, h, x0, y0, x1, y1,
                                        dx, dy, step, limit)
                    cost = sad + (abs(dx - cx) + abs(dy - cy))
                    if best is None or cost < best:
                        best = cost
                        best_vec = (dx, dy)
                        best_sad = sad
                        best_n = n
                    # コストが sad を含むため、探し直しは生の sad で比べる。
            err = best_sad / best_n
            if refine_radius and err > REFINE_ERR:
                vx, vy = best_vec
                for ddy in range(-refine_radius, refine_radius + 1):
                    dy = vy + ddy
                    for ddx in range(-refine_radius, refine_radius + 1):
                        dx = vx + ddx
                        if (dx, dy) == best_vec:
                            continue
                        sad, n = _block_sad(ga, gb, w, h, x0, y0, x1, y1,
                                            dx, dy, step, best_sad)
                        if sad < best_sad:
                            best_sad = sad
                            best_n = n
                            best_vec = (dx, dy)
                err = best_sad / best_n
            field.append(best_vec)
            errs.append(err)
    return cols, rows, field, errs


def _smooth(cols: int, rows: int, field: list[tuple[int, int]],
            errs: list[float]) -> list[tuple[int, int]]:
    """合い方の悪いブロックだけ、近傍の中央値でならす。

    良く合っているブロックまで一律にならすと、細い物のベクトルが
    周りの背景 (0,0) の中央値に潰れて消えてしまう。ならすときも、
    近傍のうち良く合っているブロックのベクトルを優先して使う。
    """
    out: list[tuple[int, int]] = []
    for by in range(rows):
        for bx in range(cols):
            i = by * cols + bx
            if errs[i] <= ERR_MAX:
                out.append(field[i])
                continue
            good: list[tuple[int, int]] = []
            alln: list[tuple[int, int]] = []
            for yy in range(max(0, by - 1), min(rows, by + 2)):
                for xx in range(max(0, bx - 1), min(cols, bx + 2)):
                    j = yy * cols + xx
                    alln.append(field[j])
                    if errs[j] <= ERR_MAX:
                        good.append(field[j])
            pool = good if good else alln
            xs = sorted(v[0] for v in pool)
            ys = sorted(v[1] for v in pool)
            out.append((xs[len(xs) // 2], ys[len(ys) // 2]))
    return out


def _propagate(ga: bytes, gb: bytes, w: int, h: int, block: int,
               step: int, cols: int, rows: int,
               field: list[tuple[int, int]], errs: list[float]
               ) -> tuple[list[tuple[int, int]], list[float]]:
    """合い方の悪いブロックに、近傍ブロックのベクトルを試す。

    大きな動きでは、ピラミッドの詰めが届かず孤立して失敗する
    ブロックが出る。隣のブロックは正しいベクトルを持っている
    ことが多いので、それを候補として差し替える。数回繰り返すと
    正しいベクトルが失敗した領域へ広がる。
    """
    field = list(field)
    errs = list(errs)
    for _ in range(3):
        changed = False
        for by in range(rows):
            for bx in range(cols):
                i = by * cols + bx
                if errs[i] <= REFINE_ERR:
                    continue
                x0, y0 = bx * block, by * block
                x1, y1 = min(x0 + block, w), min(y0 + block, h)
                cands = {field[yy * cols + xx]
                         for yy in range(max(0, by - 1), min(rows, by + 2))
                         for xx in range(max(0, bx - 1), min(cols, bx + 2))
                         if (xx, yy) != (bx, by)}
                best_vec = field[i]
                best_sad = None
                for dx, dy in cands:
                    limit = best_sad[0] if best_sad is not None else None
                    sad, n = _block_sad(ga, gb, w, h, x0, y0, x1, y1,
                                        dx, dy, step, limit)
                    if best_sad is None or sad < best_sad[0]:
                        best_sad = (sad, n)
                        best_vec = (dx, dy)
                if best_sad is not None:
                    sad, n = best_sad
                    if sad / n < errs[i]:
                        field[i] = best_vec
                        errs[i] = sad / n
                        changed = True
        if not changed:
            break
    return field, errs


def _estimate(a: Frame, b: Frame, block: int, radius: int, step: int,
              search_radius: int = 6
              ) -> tuple[int, int, list[tuple[int, int]], list[float]]:
    """a から b へのベクトル場とブロックごとの合い方を返す。

    大きな動きに届くよう、縮小した絵から一段ずつ詰めるピラミッド方式。
    一番粗い段だけ画面いっぱいに探し、後の段は前の結果のまわりだけ
    探す。その「まわり」の広さが search_radius（既定 6 = 従来どおり）。
    第3班の実測では、12 に広げると実の動きのあるペアで中間フレームの
    誤差が 12〜15% 減る代わりに推定が約 2 倍の時間になった。対応の
    ほぼ無いペアでは効かない（そちらはディゾルブ切替の領分）。
    """
    if a.width != b.width or a.height != b.height:
        raise ValueError("大きさの違う絵の間は補完できません")
    w, h = a.width, a.height
    scales = [s for s in (8, 4, 2) if w // s >= 24 and h // s >= 18]
    field: list[tuple[int, int]] | None = None
    errs: list[float] = []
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
            rx = ry = search_radius
            stp = step if s <= 2 else 3
        ga, gb = _gray(ca), _gray(cb)
        cols, rows, field, errs = _match(
            ga, gb, cw, ch, blk, rx=rx, ry=ry, step=stp,
            init=init, refine_radius=REFINE_RADIUS if s == 1 else 0)
        if s == 1:
            field, errs = _propagate(ga, gb, cw, ch, blk, stp,
                                     cols, rows, field, errs)
        prev_scale, prev_block, prev_cols, prev_rows = s, blk, cols, rows
    assert field is not None
    field = _smooth(cols, rows, field, errs)
    # ならした後のベクトルで合い方を測り直す（errs が返る場と
    # 対応していることを保証する）。
    errs = []
    for by in range(rows):
        for bx in range(cols):
            x0, y0 = bx * block, by * block
            x1, y1 = min(x0 + block, w), min(y0 + block, h)
            dx, dy = field[by * cols + bx]
            sad, n = _block_sad(ga, gb, w, h, x0, y0, x1, y1, dx, dy, step)
            errs.append(sad / n)
    return cols, rows, field, errs


def _check_block_step(block: int, step: int) -> None:
    if block <= 0:
        raise ValueError("block は正の数で指定してください")
    if step <= 0:
        raise ValueError("step は正の数で指定してください")


def _check_search_radius(search_radius: int) -> None:
    if search_radius <= 0:
        raise ValueError("探索半径は正の数で指定してください")


def estimate_motion(a: Frame, b: Frame, block: int = 16, radius: int = 10,
                    step: int = 2, search_radius: int = 6
                    ) -> tuple[int, int, list[tuple[int, int]]]:
    """a から b への動きベクトル場を返す。(列数, 行数, [(dx, dy), ...])

    search_radius はピラミッド各段で前の結果のまわりを探す半径
    （既定 6 = 従来どおり。12 は第3班の実測で、実の動きのあるペアの
    中間フレームの誤差が 12〜15% 減る選択肢。時間は約 2 倍）。
    """
    _check_block_step(block, step)
    _check_search_radius(search_radius)
    cols, rows, field, _errs = _estimate(a, b, block, radius, step,
                                         search_radius=search_radius)
    return cols, rows, field


def _reliable(cols: int, rows: int, block: int,
              field: list[tuple[int, int]], errs: list[float],
              other: list[tuple[int, int]]) -> list[bool]:
    """各ブロックの対応が信頼できるかを返す。

    信頼できるのは、合い方が良い（err が小さい）うえに、相手側の
    逆向きベクトルと打ち消し合う（前後一致）ときだけ。相手の格子は
    ベクトルの行き先の位置で引く。
    """
    out: list[bool] = []
    for by in range(rows):
        for bx in range(cols):
            i = by * cols + bx
            vx, vy = field[i]
            if errs[i] > ERR_MAX:
                out.append(False)
                continue
            if vx == 0 and vy == 0:
                # 自分の場所で良く合っている = 静止している証拠。
                # 相手側で別の物に覆われていても静止の事実は変わらない。
                out.append(True)
                continue
            cx = bx * block + block / 2 + vx
            cy = by * block + block / 2 + vy
            obx = min(cols - 1, max(0, int(cx) // block))
            oby = min(rows - 1, max(0, int(cy) // block))
            wx, wy = other[oby * cols + obx]
            fb = abs(vx + wx) + abs(vy + wy)
            tol = 3.0 + 0.2 * max(abs(vx) + abs(vy), abs(wx) + abs(wy))
            out.append(fb <= tol)
    return out


def _median_vec(votes: list[tuple[int, int]]) -> tuple[int, int]:
    xs = sorted(v[0] for v in votes)
    ys = sorted(v[1] for v in votes)
    return xs[len(xs) // 2], ys[len(ys) // 2]


def _mid_plan(cols: int, rows: int,
              field_ab: list[tuple[int, int]], ok_ab: list[bool],
              errs_ab: list[float],
              field_ba: list[tuple[int, int]], ok_ba: list[bool],
              errs_ba: list[float],
              t: float, block: int
              ) -> list[tuple[tuple[int, int], tuple[int, int], str]]:
    """中間時刻の絵の格子に (a側ベクトル, b側ベクトル, 混ぜ方) を作る。

    混ぜ方: "both" 両側から混ぜる / "a" 前だけ / "b" 後だけ /
    "near" 近い方のキーフレームだけ（対応が争われている場所）。
    静止した背景の (0,0) の票は、動く物の票があるセルでは数えない
    （物が通り過ぎる場所を背景の票が奪わないように）。
    """
    # セルごとの票: [a信頼, a全部, b信頼, b全部, 静止の票があるか]
    votes: list[list] = [[[], [], [], [], False] for _ in range(cols * rows)]

    def put(cx: float, cy: float, vx: int, vy: int, side: int,
            reliable: bool) -> None:
        bx = min(cols - 1, max(0, int(cx) // block))
        by = min(rows - 1, max(0, int(cy) // block))
        cell = votes[by * cols + bx]
        if reliable and abs(vx) + abs(vy) <= 2:
            # ほぼ静止の票は静止として扱う。特徴の無い背景の
            # 小さなゴミベクトルがセルの取り合いをしないように。
            cell[4] = True
            return
        if reliable:
            cell[side].append((vx, vy))
        cell[side + 1].append((vx, vy))

    # 動く物が居座っている場所（各絵での自宅セル）。判定はその
    # ブロック自身の合い方だけで行う。前後一致まで要求すると、
    # 相手側の端のブロックの失敗に引きずられて自宅を取りこぼす。
    home_a: set[int] = set()
    home_b: set[int] = set()
    for by in range(rows):
        for bx in range(cols):
            i = by * cols + bx
            cx, cy = bx * block + block / 2, by * block + block / 2
            vx, vy = field_ab[i]
            if errs_ab[i] <= ERR_MAX and abs(vx) + abs(vy) > 2:
                home_a.add(i)
            put(cx + t * vx, cy + t * vy, vx, vy, 0, ok_ab[i])
            wx, wy = field_ba[i]
            if errs_ba[i] <= ERR_MAX and abs(wx) + abs(wy) > 2:
                home_b.add(i)
            # b から見たベクトル w は、時刻 t では b の位置 + (1-t)*w にある。
            # a→b 向きに直すと -w。
            put(cx + (1 - t) * wx, cy + (1 - t) * wy, -wx, -wy, 2, ok_ba[i])

    plan: list[tuple[tuple[int, int], tuple[int, int], str] | None] = []
    for ra, aa, rb, ab_all, static in votes:
        va_rel = _median_vec(ra) if ra else None
        vb_rel = _median_vec(rb) if rb else None
        va_any = _median_vec(aa) if aa else None
        vb_any = _median_vec(ab_all) if ab_all else None
        if va_rel is not None and vb_rel is not None:
            d = abs(va_rel[0] - vb_rel[0]) + abs(va_rel[1] - vb_rel[1])
            m = max(abs(va_rel[0]) + abs(va_rel[1]),
                    abs(vb_rel[0]) + abs(vb_rel[1]))
            if d <= 6.0 + 0.25 * m:
                v = _median_vec(ra + rb)
                plan.append((v, v, "both"))
            else:
                plan.append((va_rel, vb_rel, "near"))
        elif va_rel is not None and vb_any is not None:
            plan.append((va_rel, vb_any, "near"))
        elif vb_rel is not None and va_any is not None:
            plan.append((va_any, vb_rel, "near"))
        elif va_rel is not None:
            plan.append((va_rel, va_rel, "a"))
        elif vb_rel is not None:
            plan.append((vb_rel, vb_rel, "b"))
        elif va_any is not None and vb_any is not None:
            plan.append((va_any, vb_any, "near"))
        elif va_any is not None:
            # 信頼できない票だけの場所は、対応が見つからなかった
            # （消える・現れる）内容の居場所。近い方だけを正とする。
            plan.append((va_any, va_any, "near"))
        elif vb_any is not None:
            plan.append((vb_any, vb_any, "near"))
        elif static:
            plan.append(((0, 0), (0, 0), "both"))
        else:
            plan.append(None)
    # 票の無いセルのうち、片方の絵でだけ物が居座っている場所は、
    # その物がまだ（もう）居ない側の背景を取る。物が通り過ぎた
    # 場所に物の絵を持ってくると残像になるため。
    for idx, p in enumerate(plan):
        if p is not None:
            continue
        in_a = idx in home_a
        in_b = idx in home_b
        if in_b and not in_a:
            plan[idx] = ((0, 0), (0, 0), "a")
        elif in_a and not in_b:
            plan[idx] = ((0, 0), (0, 0), "b")
    # 残りの票の無いセルは近傍から埋める（近い方だけから取る場所として）。
    for _ in range(cols + rows):
        if all(p is not None for p in plan):
            break
        nxt = list(plan)
        for by in range(rows):
            for bx in range(cols):
                if plan[by * cols + bx] is not None:
                    continue
                near = [plan[yy * cols + xx]
                        for yy in range(max(0, by - 1), min(rows, by + 2))
                        for xx in range(max(0, bx - 1), min(cols, bx + 2))
                        if plan[yy * cols + xx] is not None]
                if near:
                    va = _median_vec([p[0] for p in near])
                    vb = _median_vec([p[1] for p in near])
                    nxt[by * cols + bx] = (va, vb, "near")
        plan = nxt
    plan = [p if p is not None else ((0, 0), (0, 0), "near") for p in plan]
    # 「近い方」セルのうち、信頼できる物の自宅にあたる場所では、
    # 近い側を引くときもその物のベクトルで引く。自宅の画素を
    # そのまま複写すると、物がまだ着いていない時刻に物が写る。
    out: list[tuple[tuple[int, int], tuple[int, int], str]] = []
    for idx, (va, vb, mode) in enumerate(plan):
        if mode == "near":
            if idx in home_a:
                va = field_ab[idx]
            if idx in home_b:
                wx, wy = field_ba[idx]
                vb = (-wx, -wy)
        out.append((va, vb, mode))
    return out


def interpolate(a: Frame, b: Frame, t: float,
                motion: tuple | None = None,
                block: int = 16) -> Frame:
    """時刻 t（0=a, 1=b）の中間の絵を 1 枚作る。"""
    _check_block_step(block, 1)
    if not 0.0 < t < 1.0:
        raise ValueError("t は 0 と 1 の間で指定してください")
    if a.width != b.width or a.height != b.height:
        raise ValueError("大きさの違う絵の間は補完できません")
    if motion is None:
        motion = (_estimate(a, b, block, 10, 2),
                  _estimate(b, a, block, 10, 2))
    (cols, rows, field_ab, errs_ab), (cols_ba, rows_ba, field_ba, errs_ba) = motion
    # 渡された動きの格子が、この絵と block から決まる格子と合っているか。
    # 合わない物差しで計画表を引くと IndexError になるため、先に弾く。
    exp_cols = (a.width + block - 1) // block
    exp_rows = (a.height + block - 1) // block
    if ((cols, rows) != (exp_cols, exp_rows)
            or (cols_ba, rows_ba) != (exp_cols, exp_rows)
            or len(field_ab) != cols * rows or len(errs_ab) != cols * rows
            or len(field_ba) != cols * rows or len(errs_ba) != cols * rows):
        raise ValueError("動きの格子が絵の大きさと合いません")
    ok_ab = _reliable(cols, rows, block, field_ab, errs_ab, field_ba)
    ok_ba = _reliable(cols, rows, block, field_ba, errs_ba, field_ab)
    plan = _mid_plan(cols, rows, field_ab, ok_ab, errs_ab,
                     field_ba, ok_ba, errs_ba, t, block)
    w, h = a.width, a.height
    out = Frame(w, h, bytes(w * h * 3))
    od = out.data
    ad, bd = a.data, b.data
    omt = 1.0 - t
    w3 = w * 3
    # 画素ごとに sample() を呼ぶと、範囲寄せと小数部の計算が画素の数だけ
    # 繰り返される。ブロックの中では、ずらし量が整数のベクトルなので
    # サンプリング位置の小数部（＝双線形の重み）はブロック全体で一定に
    # なる。重みをブロック行ごとに 1 回だけ求めて画素を走らせる。
    # 範囲寄せが効く端にかかる区間は、従来どおり sample() で描く。
    # 浮動小数の演算の順序は sample() と同じに保つ（出力は一致する）。
    for by in range(rows):
        y0b = by * block
        y1b = min(y0b + block, h)
        for bx in range(cols):
            x0b = bx * block
            x1b = min(x0b + block, w)
            (vax, vay), (vbx, vby), mode = plan[by * cols + bx]
            if mode == "both":
                oax, oay = -t * vax, -t * vay
                obx, oby = omt * vbx, omt * vby
                for y in range(y0b, y1b):
                    fya, fyb = y + oay, y + oby
                    fxa0, fxa1 = x0b + oax, (x1b - 1) + oax
                    fxb0, fxb1 = x0b + obx, (x1b - 1) + obx
                    i = (y * w + x0b) * 3
                    if (oax == int(oax) and oay == int(oay)
                            and obx == int(obx) and oby == int(oby)
                            and 0.0 <= fya <= h - 1 and 0.0 <= fyb <= h - 1
                            and 0.0 <= fxa0 and fxa1 <= w - 1
                            and 0.0 <= fxb0 and fxb1 <= w - 1):
                        # 両側ともずらしが整数: サンプリングは画素の
                        # そのままコピーになるので、混合だけを行う。
                        ia = (int(fya) * w + int(fxa0)) * 3
                        ib = (int(fyb) * w + int(fxb0)) * 3
                        for _ in range(x0b, x1b):
                            od[i] = int(ad[ia] * omt + bd[ib] * t)
                            od[i + 1] = int(ad[ia + 1] * omt + bd[ib + 1] * t)
                            od[i + 2] = int(ad[ia + 2] * omt + bd[ib + 2] * t)
                            ia += 3
                            ib += 3
                            i += 3
                    elif (0.0 <= fya < h - 1 and 0.0 <= fyb < h - 1
                            and 0.0 <= fxa0 and fxa1 < w - 1
                            and 0.0 <= fxb0 and fxb1 < w - 1):
                        sya = int(fya)
                        tya = fya - sya
                        wy0a = 1.0 - tya
                        sxa = int(fxa0)
                        txa = fxa0 - sxa
                        wx0a = 1.0 - txa
                        ia = (sya * w + sxa) * 3
                        syb = int(fyb)
                        tyb = fyb - syb
                        wy0b = 1.0 - tyb
                        sxb = int(fxb0)
                        txb = fxb0 - sxb
                        wx0b = 1.0 - txb
                        ib = (syb * w + sxb) * 3
                        for _ in range(x0b, x1b):
                            ar = ((ad[ia] * wx0a + ad[ia + 3] * txa) * wy0a
                                  + (ad[ia + w3] * wx0a
                                     + ad[ia + w3 + 3] * txa) * tya)
                            ag = ((ad[ia + 1] * wx0a + ad[ia + 4] * txa) * wy0a
                                  + (ad[ia + w3 + 1] * wx0a
                                     + ad[ia + w3 + 4] * txa) * tya)
                            ab = ((ad[ia + 2] * wx0a + ad[ia + 5] * txa) * wy0a
                                  + (ad[ia + w3 + 2] * wx0a
                                     + ad[ia + w3 + 5] * txa) * tya)
                            br = ((bd[ib] * wx0b + bd[ib + 3] * txb) * wy0b
                                  + (bd[ib + w3] * wx0b
                                     + bd[ib + w3 + 3] * txb) * tyb)
                            bg = ((bd[ib + 1] * wx0b + bd[ib + 4] * txb) * wy0b
                                  + (bd[ib + w3 + 1] * wx0b
                                     + bd[ib + w3 + 4] * txb) * tyb)
                            bb = ((bd[ib + 2] * wx0b + bd[ib + 5] * txb) * wy0b
                                  + (bd[ib + w3 + 2] * wx0b
                                     + bd[ib + w3 + 5] * txb) * tyb)
                            od[i] = int(ar * omt + br * t)
                            od[i + 1] = int(ag * omt + bg * t)
                            od[i + 2] = int(ab * omt + bb * t)
                            ia += 3
                            ib += 3
                            i += 3
                    else:
                        for x in range(x0b, x1b):
                            ar, ag, ab = sample(a, x + oax, y + oay)
                            br, bg, bb = sample(b, x + obx, y + oby)
                            od[i] = int(ar * omt + br * t)
                            od[i + 1] = int(ag * omt + bg * t)
                            od[i + 2] = int(ab * omt + bb * t)
                            i += 3
            else:
                if mode == "a" or (mode == "near" and t < 0.5):
                    fr, dd, ox, oy = a, ad, -t * vax, -t * vay
                else:
                    fr, dd, ox, oy = b, bd, omt * vbx, omt * vby
                for y in range(y0b, y1b):
                    fy = y + oy
                    fx0 = x0b + ox
                    fx1 = (x1b - 1) + ox
                    i = (y * w + x0b) * 3
                    if (ox == int(ox) and oy == int(oy)
                            and 0.0 <= fy <= h - 1
                            and 0.0 <= fx0 and fx1 <= w - 1):
                        # ずらしが整数: サンプリングは画素のそのまま
                        # コピーになるので、行の区間を丸ごと移す。
                        ia = (int(fy) * w + int(fx0)) * 3
                        seg = (x1b - x0b) * 3
                        od[i:i + seg] = dd[ia:ia + seg]
                    elif 0.0 <= fy < h - 1 and 0.0 <= fx0 and fx1 < w - 1:
                        sy = int(fy)
                        ty = fy - sy
                        wy0 = 1.0 - ty
                        sx = int(fx0)
                        tx = fx0 - sx
                        wx0 = 1.0 - tx
                        ia = (sy * w + sx) * 3
                        for _ in range(x0b, x1b):
                            od[i] = int((dd[ia] * wx0 + dd[ia + 3] * tx) * wy0
                                        + (dd[ia + w3] * wx0
                                           + dd[ia + w3 + 3] * tx) * ty)
                            od[i + 1] = int((dd[ia + 1] * wx0
                                             + dd[ia + 4] * tx) * wy0
                                            + (dd[ia + w3 + 1] * wx0
                                               + dd[ia + w3 + 4] * tx) * ty)
                            od[i + 2] = int((dd[ia + 2] * wx0
                                             + dd[ia + 5] * tx) * wy0
                                            + (dd[ia + w3 + 2] * wx0
                                               + dd[ia + w3 + 5] * tx) * ty)
                            ia += 3
                            i += 3
                    else:
                        for x in range(x0b, x1b):
                            r, g, bl = sample(fr, x + ox, y + oy)
                            od[i] = int(r)
                            od[i + 1] = int(g)
                            od[i + 2] = int(bl)
                            i += 3
    return out


def fill_segment(a: Frame, b: Frame, count: int,
                 block: int = 16, search_radius: int = 6) -> list[Frame]:
    """a と b の間に count 枚の補完フレームを作る（時刻順）。

    search_radius は動き推定の探索半径（既定 6 = 従来どおり）。
    """
    _check_block_step(block, 1)
    _check_search_radius(search_radius)
    if count < 0:
        raise ValueError("補完の枚数は 0 以上で指定してください")
    if count == 0:
        return []
    motion = (_estimate(a, b, block, 10, 2, search_radius=search_radius),
              _estimate(b, a, block, 10, 2, search_radius=search_radius))
    return [interpolate(a, b, (i + 1) / (count + 1), motion, block)
            for i in range(count)]


@dataclass
class MotionAssessment:
    """2 枚の絵の間の動き推定がどれだけ信用できるかの測り結果。"""
    mean_err: float           # ブロックの合い方の平均（両方向の平均）
    reliable_fraction: float  # 前後一致まで通ったブロックの割合（両方向の平均）
    bad_fraction: float       # 合い方が ERR_MAX を超えたブロックの割合

    @property
    def reliable(self) -> bool:
        """動き補完を信用してよい区間かどうか。"""
        return (self.reliable_fraction >= RELIABLE_FRACTION_MIN
                and self.mean_err <= ERR_MAX)


def assess_motion(a: Frame, b: Frame, block: int = 16,
                  motion: tuple | None = None,
                  search_radius: int = 6) -> MotionAssessment:
    """動き推定の信頼度を測る。motion を渡せば推定をやり直さない。"""
    _check_block_step(block, 1)
    _check_search_radius(search_radius)
    if a.width != b.width or a.height != b.height:
        raise ValueError("大きさの違う絵の間は補完できません")
    if motion is None:
        motion = (_estimate(a, b, block, 10, 2, search_radius=search_radius),
                  _estimate(b, a, block, 10, 2, search_radius=search_radius))
    (cols, rows, field_ab, errs_ab), (_, _, field_ba, errs_ba) = motion
    ok_ab = _reliable(cols, rows, block, field_ab, errs_ab, field_ba)
    ok_ba = _reliable(cols, rows, block, field_ba, errs_ba, field_ab)
    n = cols * rows
    mean_err = (sum(errs_ab) + sum(errs_ba)) / (2 * n)
    reliable_fraction = (sum(ok_ab) + sum(ok_ba)) / (2 * n)
    bad_fraction = sum(1 for e in errs_ab + errs_ba if e > ERR_MAX) / (2 * n)
    return MotionAssessment(mean_err, reliable_fraction, bad_fraction)


def _blend(a: Frame, b: Frame, t: float) -> Frame:
    """a と b を時刻 t で線形混合した 1 枚（ディゾルブの中間フレーム）。"""
    out = Frame(a.width, a.height, bytes(a.width * a.height * 3))
    da, db, od = a.data, b.data, out.data
    keep = 1.0 - t
    for i in range(len(od)):
        od[i] = int(da[i] * keep + db[i] * t)
    return out


def fill_segment_auto(a: Frame, b: Frame, count: int,
                      block: int = 16,
                      search_radius: int = 6) -> tuple[list[Frame], str]:
    """信頼度を見て方式を選んで補完する。(フレーム列, 方式) を返す。

    方式は "inbetween"（動き補完）か "dissolve"（線形混合）。
    動き推定の信頼度が低い区間では、歪ませる補完は絵を崩壊させる
    ため、ディゾルブに自動で切り替える。推定は 1 回だけ行い、
    補完に進む場合はその結果を使い回す（余分な計算はしない）。
    search_radius は動き推定の探索半径（既定 6 = 従来どおり）。
    """
    _check_block_step(block, 1)
    _check_search_radius(search_radius)
    if count < 0:
        raise ValueError("補完の枚数は 0 以上で指定してください")
    if count == 0:
        return [], "inbetween"
    motion = (_estimate(a, b, block, 10, 2, search_radius=search_radius),
              _estimate(b, a, block, 10, 2, search_radius=search_radius))
    if assess_motion(a, b, block, motion).reliable:
        return ([interpolate(a, b, (i + 1) / (count + 1), motion, block)
                 for i in range(count)], "inbetween")
    return ([_blend(a, b, (i + 1) / (count + 1))
             for i in range(count)], "dissolve")
