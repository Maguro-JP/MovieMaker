"""プロジェクトファイル（JSON）の読み込みと検証。

編集内容を JSON に書いておき、CLI の --project で動画に組み立てる。

形式:
  {
    "frames": ["a.png", "b.png", "c.png"],
    "fps": 24,
    "segments": [{"seconds": 2.0, "transition": "inbetween"},
                 {"seconds": 1.0, "transition": "dissolve"}]
  }

frames はプロジェクトファイルからの相対パスでも書ける。segments を
省略した区間は既定（1.0 秒・inbetween）。大きさは frames の実寸から
決まるため、ここには持たない（CLI 側で読み取る）。
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field

from .pipeline import TRANSITIONS

DEFAULT_FPS = 24
DEFAULT_SECONDS = 1.0
DEFAULT_TRANSITION = "inbetween"


@dataclass
class Segment:
    seconds: float = DEFAULT_SECONDS
    transition: str = DEFAULT_TRANSITION


@dataclass
class Project:
    frame_paths: list[str]  # プロジェクトファイルの場所で解決した絶対パス
    fps: int = DEFAULT_FPS
    segments: list[Segment] = field(default_factory=list)

    @property
    def segment_seconds(self) -> list[float]:
        return [seg.seconds for seg in self.segments]

    @property
    def transitions(self) -> list[str]:
        return [seg.transition for seg in self.segments]


def load_project(path: str, *, allow_incomplete: bool = False) -> Project:
    """プロジェクトファイルを読み、検証して Project を返す。

    形式の誤り・存在しないフレーム・不正な数値は、理由つきの
    ValueError にする（黙って既定に落としたりしない）。
    編集画面だけは allow_incomplete で 0〜1 枚の編集中作品を再開できる。
    """
    if not os.path.isfile(path):
        raise ValueError(f"プロジェクトが見つかりません: {path}")
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except json.JSONDecodeError as exc:
        # json の英語の説明ではなく、壊れている位置と次の一手を日本語で伝える。
        raise ValueError(
            f"プロジェクトのファイルが壊れていて読めません（{exc.lineno} 行目 {exc.colno} 文字目のあたり）。\n"
            "保存の途中で止まった、または別のアプリで書き換えた可能性があります。"
            "控えのファイルがあればそちらを開くか、テキストエディターでその位置を直してください。"
        ) from exc
    except UnicodeDecodeError as exc:
        # codec の英語の説明ではなく、原因と直し方を日本語で伝える。
        raise ValueError(
            f"プロジェクトの文字コードが UTF-8 ではないため読めません（先頭から {exc.start} バイト目）。\n"
            "Shift_JIS などで保存し直された可能性があります。"
            "テキストエディターで文字コードを UTF-8 にして保存し直してから、もう一度開いてください。"
        ) from exc
    if not isinstance(data, dict):
        raise ValueError("プロジェクトは JSON のオブジェクトで書いてください")
    unknown = sorted(set(data) - {"frames", "fps", "segments"})
    if unknown:
        raise ValueError(
            f"プロジェクトに分からない項目があります: {', '.join(unknown)}"
            "（使えるのは frames / fps / segments です）")

    base = os.path.dirname(os.path.abspath(path))
    raw_frames = data.get("frames")
    if not isinstance(raw_frames, list) or not all(
            isinstance(p, str) for p in raw_frames):
        raise ValueError("frames は画像パスの列で指定してください")
    if len(raw_frames) < 2 and not allow_incomplete:
        raise ValueError("frames は 2 枚以上必要です")
    frame_paths: list[str] = []
    for name in raw_frames:
        full = name if os.path.isabs(name) else os.path.join(base, name)
        if not os.path.isfile(full):
            raise ValueError(f"フレームが見つかりません: {name}（{full}）")
        frame_paths.append(full)

    fps = data.get("fps", DEFAULT_FPS)
    if isinstance(fps, bool) or not isinstance(fps, (int, float)):
        raise ValueError("fps は数で指定してください")
    if not math.isfinite(fps) or fps <= 0 or int(fps) != fps:
        raise ValueError("fps は正の整数で指定してください")
    fps = int(fps)

    raw_segments = data.get("segments")
    count = max(0, len(raw_frames) - 1)
    if raw_segments is None:
        segments = [Segment() for _ in range(count)]
    else:
        if not isinstance(raw_segments, list):
            raise ValueError("segments は区間の列で指定してください")
        if len(raw_segments) != count:
            raise ValueError(
                f"segments の数が合いません: フレーム {len(raw_frames)} 枚には "
                f"{count} 区間ですが、{len(raw_segments)} 個指定されました")
        segments = []
        for i, item in enumerate(raw_segments):
            if not isinstance(item, dict):
                raise ValueError(f"区間 {i + 1} はオブジェクトで指定してください")
            unknown = sorted(set(item) - {"seconds", "transition"})
            if unknown:
                raise ValueError(
                    f"区間 {i + 1} に分からない項目があります: {', '.join(unknown)}"
                    "（使えるのは seconds / transition です）")
            sec = item.get("seconds", DEFAULT_SECONDS)
            if isinstance(sec, bool) or not isinstance(sec, (int, float)):
                raise ValueError(f"区間 {i + 1} の seconds は数で指定してください")
            if not math.isfinite(sec):
                raise ValueError(f"区間 {i + 1} の seconds は有限の数で指定してください")
            if sec < 0:
                raise ValueError(f"区間 {i + 1} の seconds が負です: {sec}")
            how = item.get("transition", DEFAULT_TRANSITION)
            if how not in TRANSITIONS:
                raise ValueError(
                    f"区間 {i + 1} の transition が分かりません: {how!r}"
                    f"（使えるのは {' / '.join(TRANSITIONS)} です）")
            segments.append(Segment(float(sec), how))
    return Project(frame_paths, fps, segments)
