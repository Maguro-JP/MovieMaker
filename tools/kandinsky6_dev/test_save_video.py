from dataclasses import replace
from pathlib import Path
import shutil
import subprocess

import numpy as np
from PIL import Image
import pytest

from tools.kandinsky6_dev.render_request import RenderCancelled, RenderResult
from tools.kandinsky6_dev.save_video import save_video

FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")
pytestmark = pytest.mark.skipif(not FFMPEG or not FFPROBE, reason="FFmpeg and FFprobe required")


@pytest.fixture
def video():
    colors = [Image.new("RGB", (864, 480), c) for c in ("navy", "orange")]
    return RenderResult(tuple(colors[n >= 60] for n in range(121)), 24, None, None, None)


def save(video, out, **opts):
    return save_video(video, out, ffmpeg=FFMPEG, ffprobe=FFPROBE, **opts)


@pytest.mark.parametrize("audio", [False, True])
def test_real_mp4(tmp_path, video, audio):
    if audio:
        time = np.arange(120_000) / 24_000  # 5.0s vs 5.041667s video
        video = replace(video, audio=(0.3 * np.sin(2 * np.pi * 440 * time)), audio_sample_rate=24_000)
    target = tmp_path / "検証.mp4"
    assert save(video, target) == target
    assert list(tmp_path.iterdir()) == [target]
    rgb = subprocess.check_output([FFMPEG, "-v", "error", "-i", str(target), "-vf", "scale=1:1",
                                   "-f", "rawvideo", "-pix_fmt", "rgb24", "-threads", "1", "-"])
    assert len(rgb) == 121 * 3 and rgb[0] < rgb[2] and rgb[-3] > rgb[-1]
    if audio:
        pcm = np.frombuffer(subprocess.check_output(
            [FFMPEG, "-v", "error", "-i", str(target), "-map", "0:a:0", "-f", "f32le", "-"]),
            dtype="<f4")
        assert abs(len(pcm) / 24_000 - 5.0) < 0.05 and max(abs(pcm)) > 0.2


@pytest.mark.parametrize("bad", [np.zeros(200), np.full(120_000, np.nan)])
def test_invalid_audio_is_not_saved(tmp_path, video, bad):
    with pytest.raises(ValueError, match="音声"):
        save(replace(video, audio=bad, audio_sample_rate=24_000), tmp_path / "bad.mp4")
    assert not list(tmp_path.iterdir())


def test_cancel_cleans_staging(tmp_path, video):
    def cancelled():
        return any(p.stat().st_size > 0 for p in tmp_path.glob("*/frames.rgb"))

    with pytest.raises(RenderCancelled):
        save(video, tmp_path / "cancel.mp4", cancel=cancelled)
    assert not list(tmp_path.iterdir())


def test_racing_output_never_overwritten(tmp_path, video, monkeypatch):
    from tools.kandinsky6_dev import save_video as module

    out = tmp_path / "race.mp4"
    real = module.publish_new_file

    def race(staged: Path, target: Path):
        target.write_bytes(b"existing")
        real(staged, target)

    monkeypatch.setattr(module, "publish_new_file", race)
    with pytest.raises(FileExistsError):
        save(video, out)
    assert out.read_bytes() == b"existing" and list(tmp_path.iterdir()) == [out]
