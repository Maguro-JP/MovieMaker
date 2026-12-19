"""書き出しの経路の時間を測る道具（性能の改善の前後比べ用）。

使い方（リポジトリの根で）:
    python tools/bench_pipeline.py --runs 5
    # 前の版と交互に測る（他の処理の混み具合の差を前後で打ち消す）
    git show <前の版>:moviemaker/inbetween.py > /tmp/old_inbetween.py
    python tools/bench_pipeline.py --runs 7 --baseline /tmp/old_inbetween.py

測るもの:
- make_animation 全体（手続き的な提供元・既定の 320x240・4 秒・24fps）
- 補完（inbetween.interpolate）単体。同じ 2 枚の間を 23 枚作る
各回の秒数（経過時間と CPU 時間）と中央値に加え、補完で作った絵と
書き出した MP4 の SHA-256 を出す。前後でハッシュが同じなら、出力は
1 バイトも変わっていない。--baseline を付けると、その inbetween.py の
interpolate と今の版を 1 回ずつ交互に差し替えて測る。
実モデルや GPU は使わない（標準ライブラリと ffmpeg だけで動く）。
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import os
import statistics
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from moviemaker import inbetween  # noqa: E402
from moviemaker.frames import fill_circle, solid, vertical_gradient  # noqa: E402
from moviemaker.pipeline import make_animation  # noqa: E402


def _pair(w: int = 320, h: int = 240):
    """背景のグラデーションの上を円が動く 2 枚（動き補完が選ばれる場面）。"""
    frames = []
    for cx in (90.0, 130.0):
        f = solid(w, h, (0, 0, 0))
        vertical_gradient(f, (40, 60, 120), (220, 140, 80))
        fill_circle(f, cx, 120.0, 30.0, (250, 240, 60))
        frames.append(f)
    return frames


def _load_baseline(path: str):
    """前の版の inbetween.py を別名のモジュールとして読み込む。"""
    spec = importlib.util.spec_from_file_location(
        "moviemaker._baseline_inbetween", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod.interpolate


def _timed(fn):
    """fn() を 1 回動かし、(経過秒, CPU 秒, 戻り値) を返す。"""
    w0, c0 = time.perf_counter(), time.process_time()
    out = fn()
    return time.perf_counter() - w0, time.process_time() - c0, out


def bench(runs: int, variants: dict, only: str | None) -> None:
    a, b = _pair()
    motion = (inbetween._estimate(a, b, 16, 10, 2),
              inbetween._estimate(b, a, 16, 10, 2))
    rec = {name: {"interpolate": [], "pipeline": [], "hash": {}}
           for name in variants}
    with tempfile.TemporaryDirectory() as d:
        for r in range(runs):
            for name, interp in variants.items():
                # pipeline は inbetween.interpolate を名前で引くため、
                # モジュールの属性を差し替えれば経路ごと切り替わる。
                inbetween.interpolate = interp
                if only != "pipeline":
                    wall, cpu, outs = _timed(lambda: [
                        interp(a, b, (i + 1) / 24, motion, 16)
                        for i in range(23)])
                    rec[name]["interpolate"].append((wall, cpu))
                    rec[name]["hash"]["interpolate"] = hashlib.sha256(
                        b"".join(bytes(f.data) for f in outs)).hexdigest()
                if only != "interpolate":
                    out = os.path.join(d, f"{name}{r}.mp4")
                    wall, cpu, _ = _timed(
                        lambda: make_animation("夕焼けの海", out))
                    rec[name]["pipeline"].append((wall, cpu))
                    with open(out, "rb") as f:
                        rec[name]["hash"]["mp4"] = hashlib.sha256(
                            f.read()).hexdigest()
    for name, r in rec.items():
        for what in ("interpolate", "pipeline"):
            if not r[what]:
                continue
            walls = [x[0] for x in r[what]]
            cpus = [x[1] for x in r[what]]
            label = "interpolate x23" if what == "interpolate" else "make_animation"
            print(f"[{name}] {label}: wall " + " ".join(f"{x:.3f}" for x in walls)
                  + f" | median wall={statistics.median(walls):.3f}s"
                  f" cpu={statistics.median(cpus):.3f}s")
        for k, v in r["hash"].items():
            print(f"[{name}] sha256 {k}={v[:16]}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--only", choices=("interpolate", "pipeline"))
    p.add_argument("--baseline", help="比べる前の版の inbetween.py")
    args = p.parse_args()
    variants = {}
    if args.baseline:
        variants["baseline"] = _load_baseline(args.baseline)
    variants["current"] = inbetween.interpolate
    bench(args.runs, variants, args.only)


if __name__ == "__main__":
    main()
