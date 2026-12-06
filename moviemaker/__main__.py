"""コマンドライン入口。

使い方:
  python -m moviemaker "青い空の下、赤いボールが左から右へ転がる" -o out.mp4
  python -m moviemaker "寄っていく" --source 元絵.png -o out.mp4
  python -m moviemaker --atelier 一式のフォルダ -o out.mp4
  python -m moviemaker "手動のラベル" --frames a.png b.png c.png -o out.mp4
  python -m moviemaker --project プロジェクト.json -o out.mp4
  python -m moviemaker "a red ball rolling" --ai -o out.mp4   # 実モデルで生成
  python -m moviemaker "a red ball rolling" --ai --model モデルID \\
      --seed 41 --steps 12 --keyframes 3 -o out.mp4          # モデルと生成条件を指定
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from .pipeline import make_animation, make_from_keyframes
from .pngcodec import read_png
from .provider import FileProvider


def _load_file_frames(paths: list[str], width: int, height: int):
    """手持ちの画像を、大きさをそろえてキーフレームとして読み込む。"""
    for p in paths:
        if not os.path.isfile(p):
            raise ValueError(f"キーフレームのファイルが見つかりません: {p}")
    provider = FileProvider(paths)
    frames = provider.keyframes("", len(paths), width, height, None)
    return frames


def _native_size(path: str) -> tuple[int, int]:
    w, h, _rgb = read_png(path)
    return w, h


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="moviemaker", description="指示から動画を作る")
    parser.add_argument("instruction", nargs="?", default=None, help="作りたい動画の指示")
    parser.add_argument("-o", "--output", default="movie.mp4", help="出力 mp4 のパス")
    parser.add_argument("--source", default=None, help="元絵（PNG）のパス。あればその絵に合わせる")
    parser.add_argument("--atelier", default=None,
                        help="AtelIer のキーフレーム一式のフォルダ。工程の絵をキーフレームにして描く過程の動画を作る")
    parser.add_argument("--frames", nargs="+", default=None, metavar="画像",
                        help="手持ちの画像をその順でキーフレームにして動画を作る")
    parser.add_argument("--project", default=None, metavar="プロジェクト.json",
                        help="編集内容を記したプロジェクトファイル（JSON）から動画を作る")
    parser.add_argument("--seconds", type=float, default=4.0, help="動画の長さ（秒）")
    parser.add_argument("--fps", type=int, default=24, help="フレームレート")
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--keyframes", type=int, default=3, help="キーフレームの枚数")
    parser.add_argument("--ai", action="store_true",
                        help="実モデル（diffusers）でキーフレームを生成する。"
                             "torch / diffusers の入った環境（moviemaker-venv 等）が必要")
    parser.add_argument("--model", default=None,
                        help="--ai で使うモデル ID（既定は DiffusersProvider の既定）")
    parser.add_argument("--prompt", default=None,
                        help="--ai でモデルへ渡すプロンプトの上書き。"
                             "指定しなければ指示がそのまま渡る")
    parser.add_argument("--negative", default=None,
                        help="--ai でモデルへ渡すネガティブプロンプト（既定は空）")
    parser.add_argument("--seed", type=int, default=None,
                        help="--ai の生成シード（既定 41）")
    parser.add_argument("--steps", type=int, default=None,
                        help="--ai の推論ステップ数（既定 12）")
    parser.add_argument("--ai-manifest", default=None, metavar="パス",
                        help="--ai で実際にモデルへ渡した内容（生成記録）を JSON で書く先")
    args = parser.parse_args(argv)
    if not args.ai:
        # --ai 専用の指定が --ai 無しで来たら、黙って無視して別の
        # プロバイダで作らず、使い方の誤りとして止める（--ai-manifest
        # と同じ扱い）。
        ai_only = [name for name, value in (
            ("--model", args.model), ("--prompt", args.prompt),
            ("--negative", args.negative), ("--seed", args.seed),
            ("--steps", args.steps), ("--ai-manifest", args.ai_manifest))
            if value is not None]
        if ai_only:
            parser.error(f"{' と '.join(ai_only)} は --ai と一緒に指定してください")
    try:
        chosen = [name for name, value in (("--atelier", args.atelier),
                                           ("--frames", args.frames),
                                           ("--project", args.project),
                                           ("--ai", args.ai)) if value]
        if len(chosen) > 1:
            raise ValueError(f"{' と '.join(chosen)} は同時に指定できません")
        if args.frames:
            paths = list(args.frames)
            if len(paths) < 2:
                raise ValueError("キーフレームのファイルは 2 枚以上必要です")
            for p in paths:
                if not os.path.isfile(p):
                    raise ValueError(f"キーフレームのファイルが見つかりません: {p}")
            native_w, native_h = _native_size(paths[0])
            width = args.width or native_w
            height = args.height or native_h
            frames = _load_file_frames(paths, width, height)
            count = len(frames) - 1
            per = args.seconds / count
            result = make_from_keyframes(
                frames, args.output, fps=args.fps,
                segment_seconds=[per] * count,
                label=args.instruction or "手動のキーフレーム")
        elif args.project:
            from .project import load_project
            project = load_project(args.project)
            native_w, native_h = _native_size(project.frame_paths[0])
            width = args.width or native_w
            height = args.height or native_h
            frames = _load_file_frames(project.frame_paths, width, height)
            result = make_from_keyframes(
                frames, args.output, fps=project.fps,
                segment_seconds=project.segment_seconds,
                transitions=project.transitions,
                label=args.instruction or "プロジェクト")
        elif args.atelier:
            from .atelier import AtelierProvider
            provider = AtelierProvider(args.atelier)
            package = provider.package
            instruction = args.instruction or package.request or "AtelIer の描画過程"
            width = args.width or package.size[0]
            height = args.height or package.size[1]
            # 奇数の大きさは黙って切り捨てず、そのまま渡す。偶数でない
            # 大きさは make_animation が理由つきの ValueError で弾く
            # （他の経路と同じ扱い）。
            result = make_animation(
                instruction, args.output, seconds=args.seconds, fps=args.fps,
                width=width, height=height, keyframe_count=len(package.stages),
                provider=provider)
        else:
            if not args.instruction:
                parser.error("指示が必要です（または --atelier / --frames / --project で指定してください）")
            provider = None
            if args.ai:
                from .ai_provider import DiffusersProvider
                provider_kwargs = {}
                if args.model is not None:
                    provider_kwargs["model_id"] = args.model
                provider = DiffusersProvider(
                    prompt=args.prompt,
                    negative_prompt=args.negative or "",
                    seed=41 if args.seed is None else args.seed,
                    steps=12 if args.steps is None else args.steps,
                    **provider_kwargs)
            result = make_animation(
                args.instruction, args.output, source_path=args.source,
                seconds=args.seconds, fps=args.fps, width=args.width or 320,
                height=args.height or 240, keyframe_count=args.keyframes,
                provider=provider)
            if provider is not None and args.ai_manifest:
                with open(args.ai_manifest, "w", encoding="utf-8") as f:
                    json.dump(provider.records, f, ensure_ascii=False, indent=2)
    except (ValueError, RuntimeError) as exc:
        print(f"失敗: {exc}", file=sys.stderr)
        return 1
    for stage in result.stages:
        print(f"[{stage.name}] {stage.detail}")
    print(f"完成: {result.video_path}（{result.total_frames} フレーム）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
