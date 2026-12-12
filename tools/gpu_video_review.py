"""Inspect the Japanese A/B prompt acceptance clips. This never runs inference."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from PIL import Image, ImageDraw

from moviemaker.ai_setup import NATIVE_VIDEO_PROFILE
from moviemaker.comfy_video import verify_changing_video
from moviemaker.pipeline import find_ffmpeg

WIDTH, HEIGHT = 240, 144
FRAME_BYTES = WIDTH * HEIGHT * 3


def red_center(frame):
    """Estimate x for a red object; reject absent or broadly red scenes."""
    if len(frame) != FRAME_BYTES:
        return None
    count = total_x = 0
    for i in range(0, len(frame), 3):
        r, g, b = frame[i:i + 3]
        if r >= 120 and r - max(g, b) >= 47:
            count += 1
            total_x += i // 3 % WIDTH
    if not 30 <= count <= WIDTH * HEIGHT // 5:
        return None
    return total_x / (count * WIDTH)


def ordered(samples, sign):
    """A direction pass needs an observable subject moving through both intervals."""
    if len(samples) != 3 or any(x is None for x in samples):
        return False
    a, b, c = samples
    return (sign * (b - a) >= .03 and sign * (c - b) >= .03
            and sign * (c - a) >= .15)


def decode(path):
    p = NATIVE_VIDEO_PROFILE
    decoder = find_ffmpeg()
    verify_changing_video(path, p["frames"], ffmpeg=decoder,
                          expected_size=(p["width"], p["height"]), expected_fps=p["fps"])
    result = subprocess.run(
        [decoder, "-nostdin", "-v", "error", "-i", str(path), "-map", "0:v:0", "-an",
         "-filter_threads", "1", "-vf", f"scale={WIDTH}:{HEIGHT}", "-fps_mode", "passthrough",
         "-threads:v", "1", "-frames:v", str(p["frames"] + 1), "-f", "rawvideo",
         "-pix_fmt", "rgb24", "pipe:1"], check=True, capture_output=True, timeout=25)
    if len(result.stdout) != p["frames"] * FRAME_BYTES:
        raise ValueError("Incomplete independent frame decode")
    frames = [result.stdout[i * FRAME_BYTES:(i + 1) * FRAME_BYTES]
              for i in (0, p["frames"] // 2, p["frames"] - 1)]
    return frames


def run(left, right, evidence):
    """Write a new evidence folder; a motion PASS never approves generation."""
    evidence.mkdir(exist_ok=False)
    report = {"scope": "codec and motion only; GPU provenance and manual review required",
              "profile": dict(NATIVE_VIDEO_PROFILE), "clips": {}}
    sheet = Image.new("RGB", (3 * WIDTH, 2 * (HEIGHT + 22)), "white")
    draw = ImageDraw.Draw(sheet)
    for n, (key, path, sign) in enumerate((("right_to_left", left, -1), ("left_to_right", right, 1))):
        row = {}
        report["clips"][key] = row
        y = n * (HEIGHT + 22)
        draw.text((6, y + 4), key.replace("_", " "), fill="black")
        try:
            frames = decode(path)
            centers = [red_center(frame) for frame in frames]
            with path.open("rb") as file:
                digest = hashlib.file_digest(file, "sha256").hexdigest()
            row.update({"sha256": digest, "motion_consistent": ordered(centers, sign),
                        "normalized_centers": centers})
            for i, frame in enumerate(frames):
                sheet.paste(Image.frombytes("RGB", (WIDTH, HEIGHT), frame), (i * WIDTH, y + 22))
        except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
            row.update({"motion_consistent": False, "error_type": type(exc).__name__})
    rows = list(report["clips"].values())
    report["automated_motion_check_passed"] = (
        all(row["motion_consistent"] for row in rows)
        and rows[0].get("sha256") != rows[1].get("sha256"))
    report["release_qualified"] = False
    sheet.save(evidence / "first-middle-last.png")
    (evidence / "review.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report["automated_motion_check_passed"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("right_to_left", type=Path)
    parser.add_argument("left_to_right", type=Path)
    parser.add_argument("new_evidence_folder", type=Path)
    args = parser.parse_args()
    raise SystemExit(0 if run(args.right_to_left, args.left_to_right, args.new_evidence_folder) else 1)


if __name__ == "__main__":
    main()
