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

編集画面は、最後に作った動画があるときだけ次の項目を足す（どれも任意）:
  "last_video": 動画のパス
  "last_request": その動画の指示（指示文・方式・秒数・シードなど）
  "last_illustration": 指示を持たない動画（待機の画面で作った物）の資料絵のパス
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
KNOWN_ITEMS = ("frames", "fps", "segments", "last_video", "last_request", "last_illustration")
REQUEST_PATHS = ("source", "reference")  # last_request の中で画像の場所を表す項目


@dataclass
class Segment:
    seconds: float = DEFAULT_SECONDS
    transition: str = DEFAULT_TRANSITION


@dataclass
class Project:
    frame_paths: list[str]  # プロジェクトファイルの場所で解決した絶対パス
    fps: int = DEFAULT_FPS
    segments: list[Segment] = field(default_factory=list)
    # 以下は編集内容ではないため、「編集が変わったか」の比較には含めない。
    last_video: str = field(default="", compare=False)
    last_request: dict | None = field(default=None, compare=False)
    ignored: list[str] = field(default_factory=list, compare=False)  # 読み飛ばした項目の名前
    last_illustration: str = field(default="", compare=False)
    extra: dict = field(default_factory=dict, compare=False)  # 読み飛ばした項目の中身。保存し直すときに書き戻す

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
    このときは後の版が足した項目があっても開き、名前を ignored、中身を extra で返す。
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
    ignored = sorted(set(data) - set(KNOWN_ITEMS))
    if ignored and not allow_incomplete:
        raise ValueError(
            f"プロジェクトに分からない項目があります: {', '.join(ignored)}"
            f"（使えるのは {' / '.join(KNOWN_ITEMS)} です）")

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

    # 動画が今あるかは調べない。無くても編集内容は使えるため、扱いは呼ぶ側が決める。
    last_video = data.get("last_video", "")
    if not isinstance(last_video, str):
        raise ValueError("last_video は動画のパスで指定してください")
    last_illustration = data.get("last_illustration", "")
    if not isinstance(last_illustration, str):
        raise ValueError("last_illustration は資料絵のパスで指定してください")
    last_request = data.get("last_request")
    if last_request is not None:
        if not isinstance(last_request, dict):
            raise ValueError("last_request はオブジェクトで指定してください")
        last_request = dict(last_request)
        for key in REQUEST_PATHS:
            if last_request.get(key) and isinstance(last_request[key], str):
                last_request[key] = os.path.normpath(os.path.join(base, last_request[key]))
    return Project(frame_paths, fps, segments,
                   os.path.normpath(os.path.join(base, last_video)) if last_video else "",
                   last_request, ignored,
                   os.path.normpath(os.path.join(base, last_illustration)) if last_illustration else "",
                   {name: data[name] for name in ignored})
