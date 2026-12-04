"""指示 → サムネイル（または元絵）→ キーフレーム → 補完 → 動画。

AtelIer が「指示 → 工程を見せながら絵」なのに対して、MovieMaker は
その先「指示 → 工程を見せながら動画」。各工程は stages に記録され、
画面や CLI から「いま何が決まったか」が見える。
"""
from __future__ import annotations

import math
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field

from . import inbetween
from .frames import Frame
from .pngcodec import write_png
from .provider import KeyframeProvider, ProceduralProvider, load_source


@dataclass
class Stage:
    name: str
    detail: str


@dataclass
class Result:
    video_path: str
    width: int
    height: int
    fps: int
    total_frames: int
    keyframes: list[Frame]
    thumbnail: Frame
    stages: list[Stage] = field(default_factory=list)


# 際限のない大きさ・長さでメモリと時間を食い潰さないための上限。
MAX_WIDTH = 4096
MAX_HEIGHT = 4096
MAX_SECONDS = 3600.0
MAX_FPS = 240
# ffmpeg がぶら下がっても全体が止まり続けないための制限（秒）。
ENCODE_TIMEOUT = 600


def _encode(frames: list[Frame], fps: int, out_path: str, workdir: str) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg が見つかりません。動画の書き出しには ffmpeg が必要です")
    frame_dir = tempfile.mkdtemp(prefix="frames-", dir=workdir)
    try:
        for i, fr in enumerate(frames):
            write_png(os.path.join(frame_dir, f"f{i:05d}.png"),
                      fr.width, fr.height, bytes(fr.data))
        # 同じファイルシステムの一時出力に書き、成功したときだけ既存の動画を置き換える。
        target = os.path.abspath(out_path)
        try:
            with tempfile.TemporaryDirectory(prefix=".moviemaker-", dir=os.path.dirname(target)) as output_dir:
                staged = os.path.join(output_dir, os.path.basename(target))
                cmd = [ffmpeg, "-y", "-framerate", str(fps),
                       "-i", os.path.join(frame_dir, "f%05d.png"),
                       "-c:v", "libx264", "-pix_fmt", "yuv420p",
                       "-movflags", "+faststart", staged]
                try:
                    proc = subprocess.run(cmd, capture_output=True, text=True,
                                          timeout=ENCODE_TIMEOUT)
                except subprocess.TimeoutExpired:
                    raise RuntimeError(f"ffmpeg が {ENCODE_TIMEOUT} 秒以内に終わりませんでした")
                if proc.returncode != 0:
                    raise RuntimeError(f"ffmpeg が失敗しました: {proc.stderr[-400:]}")
                os.replace(staged, target)
        except OSError as exc:
            raise RuntimeError(f"動画を保存できませんでした: {exc}") from exc
    finally:
        shutil.rmtree(frame_dir, ignore_errors=True)


def make_animation(instruction: str, out_path: str,
                   source_path: str | None = None,
                   seconds: float = 4.0, fps: int = 24,
                   width: int = 320, height: int = 240,
                   keyframe_count: int = 3,
                   provider: KeyframeProvider | None = None,
                   block: int = 16) -> Result:
    """指示から動画を作る。元絵があればその絵に合わせ、無ければサムネから。"""
    if not instruction or not instruction.strip():
        raise ValueError("指示が空です")
    if not math.isfinite(seconds) or not math.isfinite(fps):
        raise ValueError("秒数と fps は有限の数で指定してください")
    if seconds <= 0 or fps <= 0:
        raise ValueError("秒数と fps は正の数で指定してください")
    if seconds > MAX_SECONDS:
        raise ValueError(f"長さは {MAX_SECONDS:.0f} 秒までです")
    if fps > MAX_FPS:
        raise ValueError(f"fps は {MAX_FPS} までです")
    if width < 16 or height < 16:
        raise ValueError("大きさが小さすぎます")
    if width > MAX_WIDTH or height > MAX_HEIGHT:
        raise ValueError(f"大きさは {MAX_WIDTH}x{MAX_HEIGHT} までです")
    if width % 2 or height % 2:
        raise ValueError("幅と高さは偶数で指定してください（yuv420p の都合）")
    if keyframe_count < 2:
        raise ValueError("キーフレームは 2 枚以上必要です")
    provider = provider or ProceduralProvider()
    stages: list[Stage] = []

    source: Frame | None = None
    if source_path is not None:
        if not os.path.isfile(source_path):
            raise ValueError(f"元絵が見つかりません: {source_path}")
        source = load_source(source_path, width, height)
        stages.append(Stage("元絵", f"{source_path} を基準の絵にしました"))
    thumbnail = provider.thumbnail(instruction, width, height, source)
    if thumbnail.width != width or thumbnail.height != height:
        raise ValueError("サムネイルの大きさが指定と合いません")
    if source is None:
        if getattr(provider, "name", "") == "atelier":
            stages.append(Stage("サムネイル", "AtelIer の一式の先頭（白紙）から、工程の順に描いていきます"))
        else:
            stages.append(Stage("サムネイル", "指示から基準の 1 枚を作りました"))

    keys = provider.keyframes(instruction, keyframe_count, width, height, source)
    if len(keys) != keyframe_count:
        raise ValueError("キーフレームの枚数が指定と合いません")
    for fr in keys:
        if fr.width != width or fr.height != height:
            raise ValueError("キーフレームの大きさが指定と合いません")
    stages.append(Stage("キーフレーム", f"{len(keys)} 枚が決まりました"))

    total_target = max(len(keys), int(round(seconds * fps)))
    segments = len(keys) - 1
    # 全体が total_target 枚になるよう、補完の枚数を区間に配る（余りは最後）。
    fill_total = max(0, total_target - 1 - segments)
    fill_each = fill_total // segments
    fill_last = fill_total - fill_each * (segments - 1)
    frames: list[Frame] = [keys[0]]
    made_between = 0
    for s in range(segments):
        fill = fill_last if s == segments - 1 else fill_each
        between = inbetween.fill_segment(keys[s], keys[s + 1], fill, block=block)
        made_between += len(between)
        frames.extend(between)
        frames.append(keys[s + 1])
    stages.append(Stage("補完", f"キーフレームの間に {made_between} 枚を補完しました"))

    workdir = tempfile.mkdtemp(prefix="moviemaker-")
    try:
        _encode(frames, fps, out_path, workdir)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    stages.append(Stage("書き出し", f"{out_path}（{len(frames)} フレーム / {fps}fps）"))
    return Result(out_path, width, height, fps, len(frames), keys, thumbnail, stages)
