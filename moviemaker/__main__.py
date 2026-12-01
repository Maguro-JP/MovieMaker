"""コマンドライン入口。

使い方:
  python -m moviemaker "青い空の下、赤いボールが左から右へ転がる" -o out.mp4
  python -m moviemaker "寄っていく" --source 元絵.png -o out.mp4
  python -m moviemaker --atelier 一式のフォルダ -o out.mp4
"""
from __future__ import annotations

import argparse
import sys

from .pipeline import make_animation


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="moviemaker", description="指示から動画を作る")
    parser.add_argument("instruction", nargs="?", default=None, help="作りたい動画の指示")
    parser.add_argument("-o", "--output", default="movie.mp4", help="出力 mp4 のパス")
    parser.add_argument("--source", default=None, help="元絵（PNG）のパス。あればその絵に合わせる")
    parser.add_argument("--atelier", default=None,
                        help="AtelIer のキーフレーム一式のフォルダ。工程の絵をキーフレームにして描く過程の動画を作る")
    parser.add_argument("--seconds", type=float, default=4.0, help="動画の長さ（秒）")
    parser.add_argument("--fps", type=int, default=24, help="フレームレート")
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--keyframes", type=int, default=3, help="キーフレームの枚数")
    args = parser.parse_args(argv)
    try:
        if args.atelier:
            from .atelier import AtelierProvider
            provider = AtelierProvider(args.atelier)
            package = provider.package
            instruction = args.instruction or package.request or "AtelIer の描画過程"
            width = args.width or package.size[0]
            height = args.height or package.size[1]
            if width % 2:
                width -= 1   # yuv420p の都合で偶数にする（絵は指定の大きさに合わせて読む）
            if height % 2:
                height -= 1
            result = make_animation(
                instruction, args.output, seconds=args.seconds, fps=args.fps,
                width=width, height=height, keyframe_count=len(package.stages),
                provider=provider)
        else:
            if not args.instruction:
                parser.error("指示が必要です（または --atelier で一式を指定してください）")
            result = make_animation(
                args.instruction, args.output, source_path=args.source,
                seconds=args.seconds, fps=args.fps, width=args.width or 320,
                height=args.height or 240, keyframe_count=args.keyframes)
    except (ValueError, RuntimeError) as exc:
        print(f"失敗: {exc}", file=sys.stderr)
        return 1
    for stage in result.stages:
        print(f"[{stage.name}] {stage.detail}")
    print(f"完成: {result.video_path}（{result.total_frames} フレーム）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
