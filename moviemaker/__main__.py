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
from .provider import load_original_frames


def _load_file_frames(paths: list[str], width=None, height=None):
    for p in paths:
        if not os.path.isfile(p):
            raise ValueError(f"キーフレームのファイルが見つかりません: {p}")
    return load_original_frames(paths, width, height)


def _check_output_path(path: str, option: str) -> None:
    """書き出し先が使えるかを、生成を始める前に確かめる。

    確かめないと、キーフレームと補完を全部作り終えた後で ffmpeg が
    英語の途中で切れた文（"Error opening output ..."）を出して失敗し、
    何を直せばよいか分からない。ここでは「フォルダーを指している」
    「入れるフォルダーが無い」の 2 つだけを見る。書き込み権限は
    Windows の読み取り専用属性などで誤判定しやすいため見ない。
    """
    if os.path.isdir(path):
        raise ValueError(
            f"{option} にフォルダーが指定されています: {path}\n"
            f"ファイル名まで指定してください（例: {os.path.join(path, 'movie.mp4')}）")
    folder = os.path.dirname(os.path.abspath(path))
    if not os.path.isdir(folder):
        raise ValueError(
            f"{option} の保存先フォルダーがありません: {folder}\n"
            f"先にフォルダーを作るか、{option} に既にあるフォルダーを指定してください")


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
                        help="--ai の推論ステップ数（既定は --quality の値）")
    parser.add_argument("--quality", default=None,
                        choices=("fast", "standard", "high"),
                        help="品質プリセット（fast / standard / high）。"
                             "生成 steps と書き出し CRF の組み合わせ。"
                             "既定は standard。--steps があればそちらが優先")
    parser.add_argument("--subject", default=None,
                        choices=("person",),
                        help="--ai の題材プロファイル（person）。"
                             "人物向けの生成の既定（steps 25・生成の長辺 768・"
                             "人物向けネガティブ・guidance 7.5）になる。"
                             "題材の自動判定はせず、選んだときだけ効く。"
                             "--steps / --negative があればそちらが優先")
    parser.add_argument("--motion-radius", type=int, default=None,
                        help="動き推定の探索半径。既定は従来どおり（6）。"
                             "12 にすると実の動きのある区間で中間フレームの"
                             "誤差が 12〜15%% 減る代わりに、推定が約 2 倍の"
                             "時間になる（第3班の実測）")
    parser.add_argument("--ai-manifest", default=None, metavar="パス",
                        help="--ai で実際にモデルへ渡した内容（生成記録）を JSON で書く先")
    parser.add_argument("--no-flicker-fix", action="store_true",
                        help="ちらつき補正（フレーム平均のゲイン補正）をかけない。"
                             "既定は補正あり（実測で全体・色のちらつき −50〜−64%%、"
                             "鮮明度の低下なし）")
    args = parser.parse_args(argv)
    from .presets import DEFAULT_PRESET, resolve_preset, resolve_subject_profile
    preset = resolve_preset(args.quality or DEFAULT_PRESET)
    if not args.ai:
        # --ai 専用の指定が --ai 無しで来たら、黙って無視して別の
        # プロバイダで作らず、使い方の誤りとして止める（--ai-manifest
        # と同じ扱い）。
        ai_only = [name for name, value in (
            ("--model", args.model), ("--prompt", args.prompt),
            ("--negative", args.negative), ("--seed", args.seed),
            ("--steps", args.steps), ("--subject", args.subject),
            ("--ai-manifest", args.ai_manifest))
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
        _check_output_path(args.output, "-o")
        if args.ai_manifest:
            _check_output_path(args.ai_manifest, "--ai-manifest")
        if args.frames:
            paths = list(args.frames)
            if len(paths) < 2:
                raise ValueError("キーフレームのファイルは 2 枚以上必要です")
            for p in paths:
                if not os.path.isfile(p):
                    raise ValueError(f"キーフレームのファイルが見つかりません: {p}")
            frames = _load_file_frames(paths, args.width, args.height)
            count = len(frames) - 1
            per = args.seconds / count
            result = make_from_keyframes(
                frames, args.output, fps=args.fps,
                segment_seconds=[per] * count,
                label=args.instruction or "手動のキーフレーム",
                crf=preset["crf"], flicker_fix=False,
                motion_radius=args.motion_radius)
        elif args.project:
            from .project import load_project
            project = load_project(args.project)
            frames = _load_file_frames(project.frame_paths, args.width, args.height)
            result = make_from_keyframes(
                frames, args.output, fps=project.fps,
                segment_seconds=project.segment_seconds,
                transitions=project.transitions,
                label=args.instruction or "プロジェクト",
                crf=preset["crf"], flicker_fix=False,
                motion_radius=args.motion_radius)
        elif args.atelier:
            from .atelier import AtelierProvider
            provider = AtelierProvider(args.atelier, preserve_originals=True)
            package = provider.package
            instruction = args.instruction or package.request or "AtelIer の描画過程"
            width, height = provider.canvas(args.width, args.height)
            result = make_animation(
                instruction, args.output, seconds=args.seconds, fps=args.fps,
                width=width, height=height, keyframe_count=len(package.stages),
                provider=provider, crf=preset["crf"],
                flicker_fix=False,
                motion_radius=args.motion_radius)
        else:
            if not args.instruction:
                parser.error("指示が必要です（または --atelier / --frames / --project で指定してください）")
            provider = None
            if args.ai:
                from .ai_provider import DiffusersProvider
                # 題材プロファイルは、選ばれたときだけ生成の既定を
                # 差し替える（題材の自動判定はしない）。個別指定
                # （--steps / --negative）があればそちらが優先する。
                profile = (resolve_subject_profile(args.subject)
                           if args.subject else None)
                provider_kwargs = {}
                if args.model is not None:
                    provider_kwargs["model_id"] = args.model
                if profile is not None:
                    provider_kwargs["gen_long_side"] = profile["gen_long_side"]
                    provider_kwargs["guidance_scale"] = profile["guidance_scale"]
                negative = args.negative
                if negative is None and profile is not None:
                    negative = profile["negative_prompt"]
                steps = args.steps
                if steps is None:
                    steps = (profile["steps"] if profile is not None
                             else preset["steps"])
                provider = DiffusersProvider(
                    prompt=args.prompt,
                    negative_prompt=negative or "",
                    seed=41 if args.seed is None else args.seed,
                    steps=steps,
                    **provider_kwargs)
            # 元絵があるのに大きさが未指定なら、元絵の寸法のまま出す。
            # 解像度を半分に落とすのが細部の最大の損失（第12班の実測:
            # HF 保持率 0.077）で、従来の既定 320x240 は元絵を黙って
            # 縮小していた。--frames 等の経路と同じく元寸を既定にする。
            # 元絵が無い場合の既定 320x240 は従来どおり。
            if args.source and os.path.isfile(args.source):
                native_w, native_h = _native_size(args.source)
                width = args.width or native_w
                height = args.height or native_h
            else:
                width = args.width or 320
                height = args.height or 240
            result = make_animation(
                args.instruction, args.output, source_path=args.source,
                seconds=args.seconds, fps=args.fps, width=width,
                height=height, keyframe_count=args.keyframes,
                provider=provider, crf=preset["crf"],
                flicker_fix=not args.no_flicker_fix,
                motion_radius=args.motion_radius)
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
